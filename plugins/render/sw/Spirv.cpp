#include "Spirv.h"
#include <cr/Types.h>

#include "GlslCompiler.h"

#define SPV_ENABLE_UTILITY_CODE
#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <unordered_map>

namespace sw
{

namespace
{

constexpr u32 kNONE = UINT32_MAX;
constexpr u32 kEXT_BASE = 0x10000; // Instr::op for GLSL.std.450 instructions: kEXT_BASE + op
constexpr u16 kDONE = 0xFFFF;

enum class Kind : u8
{
	eVOID,
	eBOOL,
	eINT,
	eFLOAT,
	eVECTOR,
	eMATRIX,
	eARRAY,
	eRUNTIME_ARRAY,
	eSTRUCT,
	ePOINTER,
	eIMAGE,
	eSAMPLED_IMAGE,
	eSAMPLER,
	eFUNCTION,
	eOTHER,
};

struct Type
{
	Kind Kind = Kind::eOTHER;
	u32 Scalars = 0; // flattened scalar count of a value of this type
	u32 Element = 0; // vector/matrix/array element, pointer pointee, sampled image's image
	u32 Count = 0;   // vector size, matrix columns, array length
	bool IsSigned = false;
	u32 Storage = 0; // pointer storage class
	std::vector<u32> Members;
	std::vector<u32> MemberScalar; // flattened offset of each struct member
	u32 Dim = 0;                   // image
	bool Arrayed = false;
};

struct MemberDeco
{
	u32 Offset = 0;
	u32 MatrixStride = 16;
	bool RowMajor = false;
	int BuiltIn = -1;
};

struct Deco
{
	int Location = -1;
	int Binding = -1;
	int BuiltIn = -1;
	u32 ArrayStride = 0;
	bool Flat = false, NoPerspective = false, Block = false, BufferBlock = false;
	std::vector<MemberDeco> Members;
};

// Where a pointer points. The per-lane value in the register is the dynamic part:
// a scalar index into invocation memory, a byte offset into a buffer, or a binding slot.
enum class Space : u8
{
	eMEMORY,
	eUNIFORM,
	eSTORAGE,
	eBINDING
};

struct Pointer
{
	Space Space = Space::eMEMORY;
	u32 Buffer = 0;        // binding slot for Uniform/Storage/Binding
	u32 Pointee = 0;       // type id
	u32 MatrixStride = 16; // layout of the pointee (buffers)
	bool RowMajor = false;
	u32 VectorStride = 4; // bytes between vector components (4, or matrixStride in a row-major column)
};

struct Instr
{
	u32 Op = 0;
	u32 Dst = 0; // result register
	u32 N = 0;   // result scalars
	u32 A = 0, B = 0, C = 0;
	u32 M = 0;     // op specific
	u32 Extra = 0; // index into Impl::extra
	u32 Count = 0; // number of entries in extra
};

enum class Term : u8
{
	eBRANCH,
	eCONDITIONAL,
	eSWITCH,
	eRETURN,
	eKILL
};

struct Block
{
	u32 PhiFirst = 0, PhiEnd = 0; // in Impl::phis
	u32 First = 0, End = 0;       // in Impl::code
	Term Term = Term::eRETURN;
	u32 Cond = 0;              // register (condition or selector)
	u16 Target = 0, Other = 0; // block indices
	u32 CaseFirst = 0, CaseCount = 0;
};

struct Phi
{
	u32 Dst = 0, Scalars = 0;
	u32 Extra = 0, Count = 0; // pairs (value register, predecessor block) in Impl::extra
};

// Image sampling flags (Instr::m).
constexpr u32 kSAMPLE_EXPLICIT_LOD = 1, kSAMPLE_GRAD = 2, kSAMPLE_BIAS = 4, kSAMPLE_DREF = 8, kSAMPLE_PROJ = 16,
			  kSAMPLE_ARRAYED = 32, kSAMPLE_CUBE = 64;

} // namespace

struct Program::Impl
{
	std::vector<Word> RegTemplate; // constants and static pointers filled in
	u32 MemoryScalars = 0;
	std::vector<Block> Blocks;
	std::vector<Instr> Code;
	std::vector<Phi> Phis;
	std::vector<u32> Extra;
	std::vector<std::pair<u32, u16>> Cases; // switch literal -> block
	// Variables with an initializer, set at the start of every run: (memory scalar, constant register, scalars).
	std::vector<std::array<u32, 3>> Initializers;
	u32 MaxPhiScalars = 0;
};

namespace
{

// ------------------------------------------------------------------------------------------------
// Loader
// ------------------------------------------------------------------------------------------------
class Loader
{
public:
	Loader(const std::vector<u32>& inWords, Program& inProgram)
		: W(inWords)
		, Prog(inProgram)
		, ProgImpl(*inProgram.Data)
	{
	}

	bool Load(std::string& outError)
	{
		if (W.size() < 5 || W[0] != spv::MagicNumber)
		{
			return Fail(outError, "not a SPIR-V module");
		}
		if (!FirstPass())
		{
			return Fail(outError, ErrorText);
		}
		if (!Declarations())
		{
			return Fail(outError, ErrorText);
		}
		if (!Body())
		{
			return Fail(outError, ErrorText);
		}
		return true;
	}

private:
	bool Fail(std::string& outError, const std::string& inMessage)
	{
		outError = inMessage;
		return false;
	}
	bool Error(std::string inMessage)
	{
		if (ErrorText.empty())
		{
			ErrorText = std::move(inMessage);
		}
		return false;
	}

	template<typename F>
	void ForEach(F&& inF)
	{
		for (usize i = 5; i < W.size();)
		{
			const u32 count = W[i] >> 16;
			if (count == 0)
			{
				break;
			}
			inF(spv::Op(W[i] & 0xFFFF), &W[i], count);
			i += count;
		}
	}

	// Decorations, names of extended sets, entry point.
	bool FirstPass()
	{
		bool ok = true;
		ForEach(
			[&](spv::Op inOp, const u32* inOperands, u32 inCount)
			{
				switch (inOp)
				{
				case spv::OpCapability:
				{
					const auto cap = spv::Capability(inOperands[1]);
					if (cap == spv::CapabilityFloat64 || cap == spv::CapabilityInt64 || cap == spv::CapabilityFloat16
				        || cap == spv::CapabilityInt16 || cap == spv::CapabilityInt8)
					{
						ok = Error(std::format("unsupported capability {}", spv::CapabilityToString(cap)));
					}
					break;
				}
				case spv::OpExtInstImport:
					if (std::strcmp(reinterpret_cast<const char*>(&inOperands[2]), "GLSL.std.450") == 0)
					{
						GlslSet = inOperands[1];
					}
					break;
				case spv::OpEntryPoint:
					if (Entry == 0)
					{
						const auto model = spv::ExecutionModel(inOperands[1]);
						if (model != spv::ExecutionModelVertex && model != spv::ExecutionModelFragment)
						{
							ok = Error("only vertex and fragment shaders are supported");
							break;
						}
						Prog.Stage = model == spv::ExecutionModelVertex ? Program::Stage::eVERTEX
						                                                : Program::Stage::eFRAGMENT;
						Entry = inOperands[2];
					}
					break;
				case spv::OpDecorate:
				{
					Deco& d = Decos[inOperands[1]];
					switch (spv::Decoration(inOperands[2]))
					{
					case spv::DecorationLocation:
						d.Location = int(inOperands[3]);
						break;
					case spv::DecorationBinding:
						d.Binding = int(inOperands[3]);
						break;
					case spv::DecorationBuiltIn:
						d.BuiltIn = int(inOperands[3]);
						break;
					case spv::DecorationArrayStride:
						d.ArrayStride = inOperands[3];
						break;
					case spv::DecorationFlat:
						d.Flat = true;
						break;
					case spv::DecorationNoPerspective:
						d.NoPerspective = true;
						break;
					case spv::DecorationBlock:
						d.Block = true;
						break;
					case spv::DecorationBufferBlock:
						d.BufferBlock = true;
						break;
					default:
						break;
					}
					break;
				}
				case spv::OpMemberDecorate:
				{
					Deco& d = Decos[inOperands[1]];
					if (d.Members.size() <= inOperands[2])
					{
						d.Members.resize(inOperands[2] + 1);
					}
					MemberDeco& m = d.Members[inOperands[2]];
					switch (spv::Decoration(inOperands[3]))
					{
					case spv::DecorationOffset:
						m.Offset = inOperands[4];
						break;
					case spv::DecorationMatrixStride:
						m.MatrixStride = inOperands[4];
						break;
					case spv::DecorationRowMajor:
						m.RowMajor = true;
						break;
					case spv::DecorationColMajor:
						m.RowMajor = false;
						break;
					case spv::DecorationBuiltIn:
						m.BuiltIn = int(inOperands[4]);
						break;
					default:
						break;
					}
					break;
				}
				default:
					break;
				}
				(void) inCount;
			});
		if (Entry == 0)
		{
			return Error("no entry point");
		}
		return ok;
	}

	u32 AllocRegs(u32 inId, u32 inScalars)
	{
		u32 reg = u32(ProgImpl.RegTemplate.size());
		ProgImpl.RegTemplate.resize(ProgImpl.RegTemplate.size() + usize(std::max(inScalars, 1u)) * kLANES, Word{.U = 0});
		RegMap[inId] = reg;
		return reg;
	}

	u32 Reg(u32 inId)
	{
		auto it = RegMap.find(inId);
		if (it != RegMap.end())
		{
			return it->second;
		}
		Error(std::format("use of undefined id %{}", inId));
		return 0;
	}

	void SetConstant(u32 inReg, u32 inScalar, u32 inValue)
	{
		for (int l = 0; l < kLANES; ++l)
		{
			ProgImpl.RegTemplate[inReg + inScalar * kLANES + l].U = inValue;
		}
	}

	Type& T(u32 inId) { return Types[inId]; }
	u32 Scalars(u32 inTypeId) { return Types[inTypeId].Scalars; }

	// Numeric base of a (vector/matrix of) scalar type.
	const Type& Base(u32 inTypeId)
	{
		const Type* t = &Types[inTypeId];
		while (t->Kind == Kind::eVECTOR || t->Kind == Kind::eMATRIX)
		{
			t = &Types[t->Element];
		}
		return *t;
	}

	bool Declarations()
	{
		ForEach(
			[&](spv::Op inOp, const u32* inOperands, u32 inCount)
			{
				switch (inOp)
				{
				case spv::OpTypeVoid:
					T(inOperands[1]).Kind = Kind::eVOID;
					break;
				case spv::OpTypeBool:
					T(inOperands[1]) = {.Kind = Kind::eBOOL, .Scalars = 1};
					break;
				case spv::OpTypeInt:
					if (inOperands[2] != 32)
					{
						Error("only 32-bit integers are supported");
					}
					T(inOperands[1]) = {.Kind = Kind::eINT, .Scalars = 1, .IsSigned = inOperands[3] != 0};
					break;
				case spv::OpTypeFloat:
					if (inOperands[2] != 32)
					{
						Error("only 32-bit floats are supported");
					}
					T(inOperands[1]) = {.Kind = Kind::eFLOAT, .Scalars = 1};
					break;
				case spv::OpTypeVector:
					T(inOperands[1]) = {.Kind = Kind::eVECTOR,
					                    .Scalars = inOperands[3],
					                    .Element = inOperands[2],
					                    .Count = inOperands[3]};
					break;
				case spv::OpTypeMatrix:
					T(inOperands[1]) = {.Kind = Kind::eMATRIX,
					                    .Scalars = inOperands[3] * Scalars(inOperands[2]),
					                    .Element = inOperands[2],
					                    .Count = inOperands[3]};
					break;
				case spv::OpTypeArray:
				{
					const u32 length = ConstantU32(inOperands[3]);
					T(inOperands[1]) = {.Kind = Kind::eARRAY,
					                    .Scalars = length * Scalars(inOperands[2]),
					                    .Element = inOperands[2],
					                    .Count = length};
					break;
				}
				case spv::OpTypeRuntimeArray:
					T(inOperands[1]) = {.Kind = Kind::eRUNTIME_ARRAY, .Element = inOperands[2]};
					break;
				case spv::OpTypeStruct:
				{
					Type t{.Kind = Kind::eSTRUCT};
					for (u32 i = 2; i < inCount; ++i)
					{
						t.Members.push_back(inOperands[i]);
						t.MemberScalar.push_back(t.Scalars);
						t.Scalars += Scalars(inOperands[i]);
					}
					T(inOperands[1]) = std::move(t);
					break;
				}
				case spv::OpTypePointer:
					T(inOperands[1]) = {.Kind = Kind::ePOINTER,
					                    .Scalars = 1,
					                    .Element = inOperands[3],
					                    .Storage = inOperands[2]};
					break;
				case spv::OpTypeImage:
					T(inOperands[1]) = {.Kind = Kind::eIMAGE,
					                    .Scalars = 1,
					                    .Dim = inOperands[3],
					                    .Arrayed = inOperands[5] != 0};
					break;
				case spv::OpTypeSampledImage:
				{
					Type t = T(inOperands[2]);
					t.Kind = Kind::eSAMPLED_IMAGE;
					T(inOperands[1]) = t;
					break;
				}
				case spv::OpTypeSampler:
					T(inOperands[1]) = {.Kind = Kind::eSAMPLER, .Scalars = 1};
					break;
				case spv::OpTypeFunction:
					T(inOperands[1]).Kind = Kind::eFUNCTION;
					break;
				case spv::OpConstant:
				case spv::OpSpecConstant:
				{
					u32 reg = AllocRegs(inOperands[2], 1);
					SetConstant(reg, 0, inOperands[3]);
					Constants[inOperands[2]] = inOperands[3];
					break;
				}
				case spv::OpConstantTrue:
				case spv::OpConstantFalse:
				case spv::OpSpecConstantTrue:
				case spv::OpSpecConstantFalse:
				{
					u32 reg = AllocRegs(inOperands[2], 1);
					SetConstant(reg, 0, inOp == spv::OpConstantTrue || inOp == spv::OpSpecConstantTrue ? 1 : 0);
					break;
				}
				case spv::OpConstantNull:
				case spv::OpUndef:
					AllocRegs(inOperands[2], Scalars(inOperands[1]));
					break;
				case spv::OpConstantComposite:
				case spv::OpSpecConstantComposite:
				{
					u32 reg = AllocRegs(inOperands[2], Scalars(inOperands[1]));
					u32 s = 0;
					for (u32 i = 3; i < inCount; ++i)
					{
						const u32 src = Reg(inOperands[i]), n = Scalars(TypeOf[inOperands[i]]);
						for (u32 k = 0; k < n; ++k, ++s)
						{
							SetConstant(reg, s, ProgImpl.RegTemplate[src + k * kLANES].U);
						}
					}
					break;
				}
				case spv::OpVariable:
					if (spv::StorageClass(inOperands[3]) != spv::StorageClassFunction)
					{
						Variable(inOperands);
					}
					break;
				case spv::OpSpecConstantOp:
					Error("OpSpecConstantOp is not supported");
					break;
				default:
					break;
				}
				if (spv::Op(inOp) == spv::OpConstant || inOp == spv::OpSpecConstant || inOp == spv::OpConstantTrue
			        || inOp == spv::OpConstantFalse || inOp == spv::OpSpecConstantTrue
			        || inOp == spv::OpSpecConstantFalse || inOp == spv::OpConstantNull || inOp == spv::OpUndef
			        || inOp == spv::OpConstantComposite || inOp == spv::OpSpecConstantComposite)
				{
					TypeOf[inOperands[2]] = inOperands[1];
				}
			});
		return ErrorText.empty();
	}

	u32 ConstantU32(u32 inId)
	{
		auto it = Constants.find(inId);
		if (it == Constants.end())
		{
			Error("array length or index is not a constant");
			return 0;
		}
		return it->second;
	}

	// Global or function variable: memory or resource. Its pointer value is static.
	void Variable(const u32* inOperands)
	{
		const u32 pointerType = inOperands[1], id = inOperands[2];
		const auto storage = spv::StorageClass(inOperands[3]);
		const u32 pointee = T(pointerType).Element;
		TypeOf[id] = pointerType;
		const u32 reg = AllocRegs(id, 1);
		Pointer p{.Pointee = pointee};
		const Deco& deco = Decos[id];
		const Deco& typeDeco = Decos[pointee];

		switch (storage)
		{
		case spv::StorageClassUniform:
		case spv::StorageClassStorageBuffer:
		{
			const bool storageBuffer = storage == spv::StorageClassStorageBuffer || typeDeco.BufferBlock;
			p.Space = storageBuffer ? Space::eSTORAGE : Space::eUNIFORM;
			const int base = storageBuffer ? int(kSTORAGE_BUFFER_BINDING_BASE) : int(kUNIFORM_BINDING_BASE);
			p.Buffer = u32(std::max(deco.Binding - base, 0));
			if (p.Buffer >= kMAX_BINDINGS)
			{
				Error("buffer binding out of range");
			}
			break;
		}
		case spv::StorageClassUniformConstant:
		{
			p.Space = Space::eBINDING;
			p.Buffer = u32(std::max(deco.Binding - int(kTEXTURE_BINDING_BASE), 0));
			u32 t = pointee;
			while (T(t).Kind == Kind::eARRAY)
			{
				t = T(t).Element;
			}
			if (T(t).Kind == Kind::eIMAGE)
			{
				Error("storage images and separate textures are not supported");
			}
			else if (T(t).Kind == Kind::eSAMPLER)
			{
				Error("separate samplers are not supported (use sampler2D)");
			}
			break;
		}
		case spv::StorageClassPushConstant:
			Error("push constants are not supported");
			break;
		case spv::StorageClassWorkgroup:
			Error("shared memory is not supported");
			break;
		default:
		{ // Input, Output, Private, Function: invocation memory
			const u32 base = ProgImpl.MemoryScalars;
			ProgImpl.MemoryScalars += std::max(Scalars(pointee), 1u);
			SetConstant(reg, 0, base);
			if (inOperands[0] >> 16 > 4)
			{ // initializer
				const u32 init = inOperands[4];
				ProgImpl.Initializers.push_back({base, Reg(init), Scalars(pointee)});
			}
			if (storage == spv::StorageClassInput || storage == spv::StorageClassOutput)
			{
				InterfaceVariable(storage == spv::StorageClassInput, id, pointee, base);
			}
			break;
		}
		}
		Pointers[id] = p;
	}

	void InterfaceVariable(bool inInput, u32 inId, u32 inType, u32 inBase)
	{
		const Deco& deco = Decos[inId];
		auto builtIn = [&](int inWhich, u32 inOffset)
		{
			switch (spv::BuiltIn(inWhich))
			{
			case spv::BuiltInPosition:
				Prog.Position = inOffset;
				break;
			case spv::BuiltInFragCoord:
				Prog.FragCoord = inOffset;
				break;
			case spv::BuiltInFrontFacing:
				Prog.FrontFacing = inOffset;
				break;
			case spv::BuiltInVertexIndex:
				Prog.VertexIndex = inOffset;
				break;
			case spv::BuiltInInstanceIndex:
				Prog.InstanceIndex = inOffset;
				break;
			case spv::BuiltInFragDepth:
				Prog.FragDepth = inOffset;
				break;
			case spv::BuiltInPointSize:
			case spv::BuiltInClipDistance:
			case spv::BuiltInCullDistance:
				break; // written but not used
			default:
				Error(std::format("unsupported builtin {}", spv::BuiltInToString(spv::BuiltIn(inWhich))));
			}
		};
		if (deco.BuiltIn >= 0)
		{
			builtIn(deco.BuiltIn, inBase);
			return;
		}
		const Deco& typeDeco = Decos[inType];
		if (T(inType).Kind == Kind::eSTRUCT && !typeDeco.Members.empty() && typeDeco.Members[0].BuiltIn >= 0)
		{
			for (usize m = 0; m < typeDeco.Members.size(); ++m)
			{
				if (typeDeco.Members[m].BuiltIn >= 0)
				{
					builtIn(typeDeco.Members[m].BuiltIn, inBase + T(inType).MemberScalar[m]);
				}
			}
			return;
		}
		if (deco.Location < 0)
		{
			return;
		}
		Interface itf{.Location = u32(deco.Location),
		              .MemOffset = inBase,
		              .Scalars = Scalars(inType),
		              .IsInt = Base(inType).Kind == Kind::eINT,
		              .Flat = deco.Flat || Base(inType).Kind == Kind::eINT,
		              .NoPerspective = deco.NoPerspective};
		(inInput ? Prog.Inputs : Prog.Outputs).push_back(itf);
	}

	// Byte offsets of every scalar of `type` stored in a buffer (std140/std430 decorations).
	void BufferPlan(
		u32 inType, u32 inMatrixStride, bool inRowMajor, u32 inVectorStride, u32 inBase, std::vector<u32>& outPlan)
	{
		const Type& t = T(inType);
		switch (t.Kind)
		{
		case Kind::eBOOL:
		case Kind::eINT:
		case Kind::eFLOAT:
			outPlan.push_back(inBase);
			break;
		case Kind::eVECTOR:
			for (u32 i = 0; i < t.Count; ++i)
			{
				outPlan.push_back(inBase + i * inVectorStride);
			}
			break;
		case Kind::eMATRIX:
		{
			const u32 rows = T(t.Element).Count;
			for (u32 c = 0; c < t.Count; ++c)
			{
				for (u32 r = 0; r < rows; ++r)
				{
					outPlan.push_back(inBase + (inRowMajor ? r * inMatrixStride + c * 4 : c * inMatrixStride + r * 4));
				}
			}
			break;
		}
		case Kind::eARRAY:
			for (u32 i = 0; i < t.Count; ++i)
			{
				BufferPlan(t.Element, inMatrixStride, inRowMajor, 4, inBase + i * Decos[inType].ArrayStride, outPlan);
			}
			break;
		case Kind::eSTRUCT:
		{
			const Deco& d = Decos[inType];
			for (usize m = 0; m < t.Members.size(); ++m)
			{
				MemberDeco md = m < d.Members.size() ? d.Members[m] : MemberDeco{};
				BufferPlan(t.Members[m], md.MatrixStride, md.RowMajor, 4, inBase + md.Offset, outPlan);
			}
			break;
		}
		default:
			Error("cannot load this type from a buffer");
		}
	}

	u32 PushExtra(std::initializer_list<u32> inValues)
	{
		u32 at = u32(ProgImpl.Extra.size());
		ProgImpl.Extra.insert(ProgImpl.Extra.end(), inValues);
		return at;
	}

	// ---------------------------------------------------------------------------------------------
	// Function body
	// ---------------------------------------------------------------------------------------------
	struct RawBlock
	{
		u32 Label = 0;
		std::vector<usize> Instructions; // word offsets, terminator last
		u32 Merge = 0, ContinueTarget = 0;
		std::vector<u32> Successors;
	};

	bool Body()
	{
		// Collect the blocks of the entry point. Other functions must have been inlined.
		std::vector<RawBlock> raw;
		bool inEntry = false;
		for (usize i = 5; i < W.size();)
		{
			const u32 count = W[i] >> 16;
			if (count == 0)
			{
				break;
			}
			const auto op = spv::Op(W[i] & 0xFFFF);
			if (op == spv::OpFunction)
			{
				inEntry = W[i + 2] == Entry;
			}
			else if (op == spv::OpFunctionEnd)
			{
				inEntry = false;
			}
			else if (inEntry)
			{
				if (op == spv::OpLabel)
				{
					raw.push_back({.Label = W[i + 1]});
				}
				else if (op == spv::OpFunctionCall)
				{
					return Error("function calls are not supported (the shader was not fully inlined)");
				}
				else if (!raw.empty())
				{
					RawBlock& b = raw.back();
					b.Instructions.push_back(i);
					switch (op)
					{
					case spv::OpSelectionMerge:
						b.Merge = W[i + 1];
						break;
					case spv::OpLoopMerge:
						b.Merge = W[i + 1];
						b.ContinueTarget = W[i + 2];
						break;
					case spv::OpBranch:
						b.Successors = {W[i + 1]};
						break;
					case spv::OpBranchConditional:
						b.Successors = {W[i + 2], W[i + 3]};
						break;
					case spv::OpSwitch:
						b.Successors.push_back(W[i + 2]);
						for (u32 k = 3; k + 1 < count; k += 2)
						{
							b.Successors.push_back(W[i + k + 1]);
						}
						break;
					default:
						break;
					}
				}
			}
			i += count;
		}
		if (raw.empty())
		{
			return Error("entry point has no body");
		}

		// Structured order: reverse post-order, visiting merge and continue blocks first so they come
		// after the blocks of their construct. Lanes then always reconverge at merge blocks.
		std::unordered_map<u32, usize> byLabel;
		for (usize i = 0; i < raw.size(); ++i)
		{
			byLabel[raw[i].Label] = i;
		}
		std::vector<usize> postOrder;
		std::vector<u8> visited(raw.size(), 0);
		auto visit = [&](auto&& inSelf, usize inB) -> void
		{
			visited[inB] = 1;
			std::vector<u32> next;
			if (raw[inB].Merge)
			{
				next.push_back(raw[inB].Merge);
			}
			if (raw[inB].ContinueTarget)
			{
				next.push_back(raw[inB].ContinueTarget);
			}
			for (auto it = raw[inB].Successors.rbegin(); it != raw[inB].Successors.rend(); ++it)
			{
				next.push_back(*it);
			}
			for (u32 label : next)
			{
				auto found = byLabel.find(label);
				if (found != byLabel.end() && !visited[found->second])
				{
					inSelf(inSelf, found->second);
				}
			}
			postOrder.push_back(inB);
		};
		visit(visit, 0);
		if (postOrder.size() >= kDONE)
		{
			return Error("too many blocks");
		}
		std::vector<usize> order(postOrder.rbegin(), postOrder.rend());
		for (usize i = 0; i < order.size(); ++i)
		{
			BlockIndexMap[raw[order[i]].Label] = u16(i);
		}

		// Registers of every result first (phis may refer to values defined later).
		for (usize bi : order)
		{
			for (usize at : raw[bi].Instructions)
			{
				bool hasResult = false, hasType = false;
				spv::HasResultAndType(spv::Op(W[at] & 0xFFFF), &hasResult, &hasType);
				if (!hasResult || !hasType)
				{
					continue;
				}
				const u32 type = W[at + 1], id = W[at + 2];
				TypeOf[id] = type;
				if (spv::Op(W[at] & 0xFFFF) == spv::OpVariable)
				{
					Variable(&W[at]);
				}
				else
				{
					AllocRegs(id, Scalars(type));
				}
			}
		}

		ProgImpl.Blocks.resize(order.size());
		for (usize i = 0; i < order.size(); ++i)
		{
			if (!DecodeBlock(raw[order[i]], ProgImpl.Blocks[i]))
			{
				return false;
			}
		}

		const Block& entry = ProgImpl.Blocks[0];
		Prog.IsEmpty = ProgImpl.Blocks.size() == 1 && entry.First == entry.End && entry.Term == Term::eRETURN;
		return ErrorText.empty();
	}

	u16 BlockIndex(u32 inLabel)
	{
		auto it = BlockIndexMap.find(inLabel);
		if (it == BlockIndexMap.end())
		{
			Error("branch to an unreachable block");
			return 0;
		}
		return it->second;
	}

	bool DecodeBlock(const RawBlock& inRaw, Block& outBlock)
	{
		outBlock.PhiFirst = u32(ProgImpl.Phis.size());
		for (usize at : inRaw.Instructions)
		{
			if (spv::Op(W[at] & 0xFFFF) != spv::OpPhi)
			{
				continue;
			}
			const u32 count = W[at] >> 16;
			Phi phi{.Dst = Reg(W[at + 2]), .Scalars = Scalars(W[at + 1]), .Extra = u32(ProgImpl.Extra.size())};
			for (u32 k = 3; k + 1 < count; k += 2)
			{
				ProgImpl.Extra.push_back(Reg(W[at + k]));
				ProgImpl.Extra.push_back(BlockIndex(W[at + k + 1]));
				++phi.Count;
			}
			ProgImpl.MaxPhiScalars += phi.Scalars;
			ProgImpl.Phis.push_back(phi);
		}
		outBlock.PhiEnd = u32(ProgImpl.Phis.size());
		outBlock.First = u32(ProgImpl.Code.size());

		for (usize at : inRaw.Instructions)
		{
			const auto op = spv::Op(W[at] & 0xFFFF);
			const u32* in = &W[at];
			const u32 count = in[0] >> 16;
			switch (op)
			{
			case spv::OpPhi:
			case spv::OpSelectionMerge:
			case spv::OpLoopMerge:
			case spv::OpVariable: // static pointer, allocated above
			case spv::OpLine:
			case spv::OpNoLine:
			case spv::OpNop:
			case spv::OpLifetimeStart:
			case spv::OpLifetimeStop:
			case spv::OpUndef:
				break;
			case spv::OpBranch:
				outBlock.Term = Term::eBRANCH;
				outBlock.Target = BlockIndex(in[1]);
				break;
			case spv::OpBranchConditional:
				outBlock.Term = Term::eCONDITIONAL;
				outBlock.Cond = Reg(in[1]);
				outBlock.Target = BlockIndex(in[2]);
				outBlock.Other = BlockIndex(in[3]);
				break;
			case spv::OpSwitch:
				outBlock.Term = Term::eSWITCH;
				outBlock.Cond = Reg(in[1]);
				outBlock.Target = BlockIndex(in[2]);
				outBlock.CaseFirst = u32(ProgImpl.Cases.size());
				for (u32 k = 3; k + 1 < count; k += 2)
				{
					ProgImpl.Cases.push_back({in[k], BlockIndex(in[k + 1])});
				}
				outBlock.CaseCount = u32(ProgImpl.Cases.size()) - outBlock.CaseFirst;
				break;
			case spv::OpReturn:
				outBlock.Term = Term::eRETURN;
				break;
			case spv::OpUnreachable:
				outBlock.Term = Term::eRETURN;
				break;
			case spv::OpKill:
			case spv::OpTerminateInvocation:
				outBlock.Term = Term::eKILL;
				Prog.CanDiscard = true;
				break;
			case spv::OpReturnValue:
				return Error("OpReturnValue in the entry point");
			default:
				if (!DecodeInstruction(op, in, count))
				{
					return false;
				}
				break;
			}
		}
		outBlock.End = u32(ProgImpl.Code.size());
		return ErrorText.empty();
	}

	bool DecodeInstruction(spv::Op inOp, const u32* inOperands, u32 inCount)
	{
		bool hasResult = false, hasType = false;
		spv::HasResultAndType(inOp, &hasResult, &hasType);
		Instr ins{.Op = u32(inOp)};
		u32 type = 0;
		if (hasResult && hasType)
		{
			type = inOperands[1];
			ins.Dst = Reg(inOperands[2]);
			ins.N = Scalars(type);
		}
		auto operand = [&](u32 inK) { return Reg(inOperands[inK]); };

		switch (inOp)
		{
		// --- memory ---
		case spv::OpAccessChain:
		case spv::OpInBoundsAccessChain:
			return AccessChain(inOperands, inCount);
		case spv::OpLoad:
		{
			ins.A = operand(3);
			const Pointer& p = PointerOf(inOperands[3]);
			ins.M = u32(p.Space);
			ins.B = p.Buffer;
			if (p.Space == Space::eUNIFORM || p.Space == Space::eSTORAGE)
			{
				std::vector<u32> plan;
				BufferPlan(p.Pointee, p.MatrixStride, p.RowMajor, p.VectorStride, 0, plan);
				ins.Extra = u32(ProgImpl.Extra.size());
				ins.Count = u32(plan.size());
				ProgImpl.Extra.insert(ProgImpl.Extra.end(), plan.begin(), plan.end());
			}
			break;
		}
		case spv::OpStore:
		{
			const Pointer& p = PointerOf(inOperands[1]);
			if (p.Space != Space::eMEMORY)
			{
				return Error("stores to buffers or images are not supported");
			}
			ins.A = operand(1);
			ins.B = operand(2);
			ins.N = Scalars(p.Pointee);
			break;
		}
		case spv::OpCopyMemory:
		{
			const Pointer& dst = PointerOf(inOperands[1]);
			const Pointer& src = PointerOf(inOperands[2]);
			if (dst.Space != Space::eMEMORY || src.Space != Space::eMEMORY)
			{
				return Error("OpCopyMemory is only supported between variables");
			}
			ins.A = operand(1);
			ins.B = operand(2);
			ins.N = Scalars(dst.Pointee);
			break;
		}
		case spv::OpCopyObject:
		case spv::OpCopyLogical:
			ins.Op = spv::OpCopyObject;
			ins.A = operand(3);
			if (T(type).Kind == Kind::ePOINTER)
			{
				Pointers[inOperands[2]] = PointerOf(inOperands[3]);
			}
			break;

		// --- composites ---
		case spv::OpCompositeConstruct:
		{
			ins.Extra = u32(ProgImpl.Extra.size());
			for (u32 k = 3; k < inCount; ++k)
			{
				ProgImpl.Extra.push_back(operand(k));
				ProgImpl.Extra.push_back(Scalars(TypeOf[inOperands[k]]));
				++ins.Count;
			}
			break;
		}
		case spv::OpCompositeExtract:
		case spv::OpCompositeInsert:
		{
			const bool insert = inOp == spv::OpCompositeInsert;
			const u32 composite = insert ? inOperands[4] : inOperands[3];
			u32 t = TypeOf[composite], offset = 0;
			for (u32 k = insert ? 5 : 4; k < inCount; ++k)
			{
				const Type& ct = T(t);
				if (ct.Kind == Kind::eSTRUCT)
				{
					offset += ct.MemberScalar[inOperands[k]];
					t = ct.Members[inOperands[k]];
				}
				else
				{
					offset += inOperands[k] * Scalars(ct.Element);
					t = ct.Element;
				}
			}
			ins.A = Reg(composite);
			ins.M = offset;
			if (insert)
			{
				ins.B = operand(3);
				ins.C = Scalars(t);
			}
			break;
		}
		case spv::OpVectorShuffle:
		{
			ins.A = operand(3);
			ins.B = operand(4);
			ins.M = Scalars(TypeOf[inOperands[3]]);
			ins.Extra = u32(ProgImpl.Extra.size());
			for (u32 k = 5; k < inCount; ++k)
			{
				ProgImpl.Extra.push_back(inOperands[k]);
			}
			break;
		}
		case spv::OpVectorExtractDynamic:
			ins.A = operand(3);
			ins.B = operand(4);
			ins.M = Scalars(TypeOf[inOperands[3]]);
			break;
		case spv::OpVectorInsertDynamic:
			ins.A = operand(3);
			ins.B = operand(4);
			ins.C = operand(5);
			break;
		case spv::OpTranspose:
			ins.A = operand(3);
			ins.M = T(T(type).Element).Count; // result rows = source columns
			break;
		case spv::OpSelect:
			ins.A = operand(3);
			ins.B = operand(4);
			ins.C = operand(5);
			ins.M = Scalars(TypeOf[inOperands[3]]); // 1: scalar condition for a composite
			break;

		// --- one operand, component-wise ---
		case spv::OpFNegate:
		case spv::OpSNegate:
		case spv::OpNot:
		case spv::OpLogicalNot:
		case spv::OpConvertFToS:
		case spv::OpConvertFToU:
		case spv::OpConvertSToF:
		case spv::OpConvertUToF:
		case spv::OpBitcast:
		case spv::OpUConvert:
		case spv::OpSConvert:
		case spv::OpFConvert:
		case spv::OpQuantizeToF16:
		case spv::OpIsNan:
		case spv::OpIsInf:
		case spv::OpDPdx:
		case spv::OpDPdy:
		case spv::OpFwidth:
		case spv::OpDPdxFine:
		case spv::OpDPdyFine:
		case spv::OpFwidthFine:
		case spv::OpDPdxCoarse:
		case spv::OpDPdyCoarse:
		case spv::OpFwidthCoarse:
			ins.A = operand(3);
			break;
		case spv::OpAny:
		case spv::OpAll:
			ins.A = operand(3);
			ins.M = Scalars(TypeOf[inOperands[3]]);
			break;

		// --- two operands, component-wise ---
		case spv::OpFAdd:
		case spv::OpFSub:
		case spv::OpFMul:
		case spv::OpFDiv:
		case spv::OpFMod:
		case spv::OpFRem:
		case spv::OpIAdd:
		case spv::OpISub:
		case spv::OpIMul:
		case spv::OpSDiv:
		case spv::OpUDiv:
		case spv::OpSMod:
		case spv::OpSRem:
		case spv::OpUMod:
		case spv::OpShiftLeftLogical:
		case spv::OpShiftRightLogical:
		case spv::OpShiftRightArithmetic:
		case spv::OpBitwiseAnd:
		case spv::OpBitwiseOr:
		case spv::OpBitwiseXor:
		case spv::OpLogicalAnd:
		case spv::OpLogicalOr:
		case spv::OpLogicalEqual:
		case spv::OpLogicalNotEqual:
		case spv::OpIEqual:
		case spv::OpINotEqual:
		case spv::OpSLessThan:
		case spv::OpSLessThanEqual:
		case spv::OpSGreaterThan:
		case spv::OpSGreaterThanEqual:
		case spv::OpULessThan:
		case spv::OpULessThanEqual:
		case spv::OpUGreaterThan:
		case spv::OpUGreaterThanEqual:
		case spv::OpFOrdEqual:
		case spv::OpFOrdNotEqual:
		case spv::OpFOrdLessThan:
		case spv::OpFOrdLessThanEqual:
		case spv::OpFOrdGreaterThan:
		case spv::OpFOrdGreaterThanEqual:
		case spv::OpFUnordEqual:
		case spv::OpFUnordNotEqual:
		case spv::OpFUnordLessThan:
		case spv::OpFUnordLessThanEqual:
		case spv::OpFUnordGreaterThan:
		case spv::OpFUnordGreaterThanEqual:
			ins.A = operand(3);
			ins.B = operand(4);
			break;

		// --- linear algebra ---
		case spv::OpVectorTimesScalar:
		case spv::OpMatrixTimesScalar:
			ins.A = operand(3);
			ins.B = operand(4);
			break;
		case spv::OpDot:
			ins.A = operand(3);
			ins.B = operand(4);
			ins.M = Scalars(TypeOf[inOperands[3]]);
			break;
		case spv::OpMatrixTimesVector:
		{ // (rows x cols) * cols -> rows
			const Type& mt = T(TypeOf[inOperands[3]]);
			ins.A = operand(3);
			ins.B = operand(4);
			ins.M = mt.Count; // columns
			break;
		}
		case spv::OpVectorTimesMatrix:
		{ // rows * (rows x cols) -> cols
			const Type& mt = T(TypeOf[inOperands[4]]);
			ins.A = operand(3);
			ins.B = operand(4);
			ins.M = T(mt.Element).Count; // rows
			break;
		}
		case spv::OpMatrixTimesMatrix:
		{ // (R x K) * (K x C)
			const Type& lt = T(TypeOf[inOperands[3]]);
			ins.A = operand(3);
			ins.B = operand(4);
			ins.M = lt.Count;            // K
			ins.C = T(lt.Element).Count; // R
			break;
		}
		case spv::OpOuterProduct:
			ins.A = operand(3);
			ins.B = operand(4);
			ins.M = Scalars(TypeOf[inOperands[3]]); // rows
			break;

		// --- images ---
		case spv::OpSampledImage:
			return Error("separate samplers are not supported (use sampler2D)");
		case spv::OpImage:
			ins.Op = spv::OpCopyObject;
			ins.A = operand(3);
			break;
		case spv::OpImageSampleImplicitLod:
		case spv::OpImageSampleExplicitLod:
		case spv::OpImageSampleDrefImplicitLod:
		case spv::OpImageSampleDrefExplicitLod:
		case spv::OpImageSampleProjImplicitLod:
		case spv::OpImageSampleProjExplicitLod:
		case spv::OpImageSampleProjDrefImplicitLod:
		case spv::OpImageSampleProjDrefExplicitLod:
			return ImageSample(inOp, inOperands, inCount, ins);
		case spv::OpImageFetch:
			ins.A = operand(3);
			ins.B = operand(4);
			ins.C = kNONE;
			if (inCount > 5 && (inOperands[5] & spv::ImageOperandsLodMask))
			{
				ins.C = operand(6);
			}
			ins.M = T(TypeOf[inOperands[3]]).Arrayed ? kSAMPLE_ARRAYED : 0;
			break;
		case spv::OpImageQuerySizeLod:
		case spv::OpImageQuerySize:
			ins.A = operand(3);
			ins.B = inOp == spv::OpImageQuerySizeLod ? operand(4) : kNONE;
			break;
		case spv::OpImageQueryLevels:
			ins.A = operand(3);
			break;

		// --- fragment ---
		case spv::OpDemoteToHelperInvocation:
			Prog.CanDiscard = true;
			break;
		case spv::OpIsHelperInvocationEXT:
			break;

		case spv::OpExtInst:
			return ExtInst(inOperands, inCount, ins);

		default:
			return Error(std::format("unsupported instruction {}", spv::OpToString(inOp)));
		}
		ProgImpl.Code.push_back(ins);
		return ErrorText.empty();
	}

	const Pointer& PointerOf(u32 inId)
	{
		auto it = Pointers.find(inId);
		if (it == Pointers.end())
		{
			Error(std::format("unknown pointer %{}", inId));
			static Pointer none;
			return none;
		}
		return it->second;
	}

	// Pointer arithmetic: static part folded, dynamic indices kept as (register, stride, signed).
	bool AccessChain(const u32* inOperands, u32 inCount)
	{
		const u32 type = inOperands[1], id = inOperands[2];
		Pointer p = PointerOf(inOperands[3]);
		const bool memory = p.Space == Space::eMEMORY || p.Space == Space::eBINDING;
		u32 current = p.Pointee, staticOffset = 0;
		Instr ins{.Op = spv::OpAccessChain,
		          .Dst = Reg(id),
		          .A = Reg(inOperands[3]),
		          .Extra = u32(ProgImpl.Extra.size())};
		for (u32 k = 4; k < inCount; ++k)
		{
			const Type& t = T(current);
			const u32 index = inOperands[k];
			u32 stride = 0, next = 0;
			switch (t.Kind)
			{
			case Kind::eSTRUCT:
			{
				const u32 m = ConstantU32(index);
				next = t.Members[m];
				if (memory)
				{
					staticOffset += t.MemberScalar[m];
				}
				else
				{
					const Deco& d = Decos[current];
					MemberDeco md = m < d.Members.size() ? d.Members[m] : MemberDeco{};
					staticOffset += md.Offset;
					p.MatrixStride = md.MatrixStride;
					p.RowMajor = md.RowMajor;
				}
				current = next;
				continue;
			}
			case Kind::eARRAY:
			case Kind::eRUNTIME_ARRAY:
				next = t.Element;
				stride = memory ? Scalars(next) : Decos[current].ArrayStride;
				break;
			case Kind::eMATRIX:
				next = t.Element;
				stride = memory ? Scalars(next) : (p.RowMajor ? 4 : p.MatrixStride);
				if (!memory)
				{
					p.VectorStride = p.RowMajor ? p.MatrixStride : 4;
				}
				break;
			case Kind::eVECTOR:
				next = t.Element;
				stride = memory ? 1 : p.VectorStride;
				break;
			default:
				return Error("bad access chain");
			}
			auto constant = Constants.find(index);
			if (constant != Constants.end())
			{
				staticOffset += constant->second * stride;
			}
			else
			{
				ProgImpl.Extra.push_back(Reg(index));
				ProgImpl.Extra.push_back(stride);
				++ins.Count;
			}
			current = next;
		}
		if (T(type).Kind != Kind::ePOINTER)
		{
			return Error("access chain without a pointer type");
		}
		p.Pointee = current;
		if (T(current).Kind != Kind::eMATRIX && T(current).Kind != Kind::eVECTOR)
		{
			p.VectorStride = 4;
		}
		ins.M = staticOffset;
		Pointers[id] = p;
		ProgImpl.Code.push_back(ins);
		return ErrorText.empty();
	}

	bool ImageSample(spv::Op inOp, const u32* inOperands, u32 inCount, Instr& outInstr)
	{
		const bool dref = inOp == spv::OpImageSampleDrefImplicitLod || inOp == spv::OpImageSampleDrefExplicitLod
		                  || inOp == spv::OpImageSampleProjDrefImplicitLod
		                  || inOp == spv::OpImageSampleProjDrefExplicitLod;
		const bool proj = inOp == spv::OpImageSampleProjImplicitLod || inOp == spv::OpImageSampleProjExplicitLod
		                  || inOp == spv::OpImageSampleProjDrefImplicitLod
		                  || inOp == spv::OpImageSampleProjDrefExplicitLod;
		const Type& image = T(TypeOf[inOperands[3]]);
		outInstr.Op = spv::OpImageSampleImplicitLod; // one implementation, flags below
		outInstr.A = Reg(inOperands[3]);
		outInstr.B = Reg(inOperands[4]);
		outInstr.C = kNONE;
		outInstr.M = (dref ? kSAMPLE_DREF : 0) | (proj ? kSAMPLE_PROJ : 0) | (image.Arrayed ? kSAMPLE_ARRAYED : 0)
		             | (image.Dim == spv::DimCube ? kSAMPLE_CUBE : 0);
		// Cube maps: explicit LOD only (no derivative-based level selection yet).
		if (image.Dim == spv::DimCube
		    && (inOp != spv::OpImageSampleExplicitLod || image.Arrayed || inCount <= 5
		        || (inOperands[5] & spv::ImageOperandsGradMask)))
		{
			return Error("cube maps support only textureLod on samplerCube");
		}
		u32 k = 5;
		if (dref)
		{
			outInstr.C = Reg(inOperands[k++]);
		}
		// Image operands: lod / bias / grad registers in extra.
		u32 lod = kNONE, bias = kNONE, gradX = kNONE, gradY = kNONE;
		if (k < inCount)
		{
			const u32 mask = inOperands[k++];
			if (mask & spv::ImageOperandsBiasMask)
			{
				bias = Reg(inOperands[k++]);
			}
			if (mask & spv::ImageOperandsLodMask)
			{
				lod = Reg(inOperands[k++]);
			}
			if (mask & spv::ImageOperandsGradMask)
			{
				gradX = Reg(inOperands[k++]);
				gradY = Reg(inOperands[k++]);
			}
			if (mask & ~u32(spv::ImageOperandsBiasMask | spv::ImageOperandsLodMask | spv::ImageOperandsGradMask))
			{
				return Error("texture offsets and other image operands are not supported");
			}
		}
		if (lod != kNONE)
		{
			outInstr.M |= kSAMPLE_EXPLICIT_LOD;
		}
		if (gradX != kNONE)
		{
			outInstr.M |= kSAMPLE_GRAD;
		}
		if (bias != kNONE)
		{
			outInstr.M |= kSAMPLE_BIAS;
		}
		outInstr.Extra = PushExtra({lod, bias, gradX, gradY});
		ProgImpl.Code.push_back(outInstr);
		return ErrorText.empty();
	}

	bool ExtInst(const u32* inOperands, u32 inCount, Instr& outInstr)
	{
		if (inOperands[3] != GlslSet)
		{
			return Error("unsupported extended instruction set");
		}
		const u32 glsl = inOperands[4];
		outInstr.Op = kEXT_BASE + glsl;
		outInstr.A = inCount > 5 ? Reg(inOperands[5]) : 0;
		outInstr.B = inCount > 6 ? Reg(inOperands[6]) : 0;
		outInstr.C = inCount > 7 ? Reg(inOperands[7]) : 0;
		outInstr.M = inCount > 5 ? Scalars(TypeOf[inOperands[5]]) : 0; // first operand size (Length, Distance, ...)
		switch (glsl)
		{
		case GLSLstd450Round:
		case GLSLstd450RoundEven:
		case GLSLstd450Trunc:
		case GLSLstd450FAbs:
		case GLSLstd450SAbs:
		case GLSLstd450FSign:
		case GLSLstd450SSign:
		case GLSLstd450Floor:
		case GLSLstd450Ceil:
		case GLSLstd450Fract:
		case GLSLstd450Radians:
		case GLSLstd450Degrees:
		case GLSLstd450Sin:
		case GLSLstd450Cos:
		case GLSLstd450Tan:
		case GLSLstd450Asin:
		case GLSLstd450Acos:
		case GLSLstd450Atan:
		case GLSLstd450Sinh:
		case GLSLstd450Cosh:
		case GLSLstd450Tanh:
		case GLSLstd450Asinh:
		case GLSLstd450Acosh:
		case GLSLstd450Atanh:
		case GLSLstd450Atan2:
		case GLSLstd450Pow:
		case GLSLstd450Exp:
		case GLSLstd450Log:
		case GLSLstd450Exp2:
		case GLSLstd450Log2:
		case GLSLstd450Sqrt:
		case GLSLstd450InverseSqrt:
		case GLSLstd450FMin:
		case GLSLstd450UMin:
		case GLSLstd450SMin:
		case GLSLstd450FMax:
		case GLSLstd450UMax:
		case GLSLstd450SMax:
		case GLSLstd450FClamp:
		case GLSLstd450UClamp:
		case GLSLstd450SClamp:
		case GLSLstd450FMix:
		case GLSLstd450Step:
		case GLSLstd450SmoothStep:
		case GLSLstd450Fma:
		case GLSLstd450Ldexp:
		case GLSLstd450NMin:
		case GLSLstd450NMax:
		case GLSLstd450NClamp:
		case GLSLstd450Length:
		case GLSLstd450Distance:
		case GLSLstd450Cross:
		case GLSLstd450Normalize:
		case GLSLstd450FaceForward:
		case GLSLstd450Reflect:
		case GLSLstd450Refract:
		case GLSLstd450Determinant:
		case GLSLstd450MatrixInverse:
		case GLSLstd450PackHalf2x16:
		case GLSLstd450UnpackHalf2x16:
		case GLSLstd450PackUnorm4x8:
		case GLSLstd450UnpackUnorm4x8:
			break;
		default:
			return Error(std::format("unsupported GLSL.std.450 instruction {}", glsl));
		}
		ProgImpl.Code.push_back(outInstr);
		return ErrorText.empty();
	}

	const std::vector<u32>& W;
	Program& Prog;
	Program::Impl& ProgImpl;
	std::string ErrorText;
	u32 Entry = 0, GlslSet = kNONE;
	std::unordered_map<u32, Type> Types;
	std::unordered_map<u32, Deco> Decos;
	std::unordered_map<u32, u32> RegMap, TypeOf, Constants;
	std::unordered_map<u32, Pointer> Pointers;
	std::unordered_map<u32, u16> BlockIndexMap;
};

// ------------------------------------------------------------------------------------------------
// Execution helpers
// ------------------------------------------------------------------------------------------------
inline Word F(float inF)
{
	return Word{.F = inF};
}
inline Word I(i32 inI)
{
	return Word{.I = inI};
}
inline Word U(u32 inU)
{
	return Word{.U = inU};
}
inline Word B(bool inB)
{
	return Word{.U = inB ? 1u : 0u};
}

i32 FloatToInt(float inF)
{
	if (!(inF == inF))
	{
		return 0;
	}
	if (inF >= 2147483647.0f)
	{
		return std::numeric_limits<i32>::max();
	}
	if (inF <= -2147483648.0f)
	{
		return std::numeric_limits<i32>::min();
	}
	return i32(inF);
}

u32 FloatToUint(float inF)
{
	if (!(inF > 0.0f))
	{
		return 0;
	}
	if (inF >= 4294967295.0f)
	{
		return std::numeric_limits<u32>::max();
	}
	return u32(inF);
}

float Sign(float inX)
{
	return inX > 0.0f ? 1.0f : inX < 0.0f ? -1.0f : 0.0f;
}

} // namespace

std::shared_ptr<Program> Program::Load(const std::vector<u32>& inSpirv, std::string& outError)
{
	auto program = std::make_shared<Program>();
	program->Data = std::make_shared<Impl>();
	Loader loader(inSpirv, *program);
	if (!loader.Load(outError))
	{
		return nullptr;
	}
	return program;
}

Invocation::Invocation(std::shared_ptr<const Program> inProgram)
	: Source(std::move(inProgram))
{
	Regs = Source->Data->RegTemplate;
	MemoryWords.assign(usize(Source->Data->MemoryScalars) * kLANES, Word{.U = 0});
	PhiTemp.resize(usize(Source->Data->MaxPhiScalars) * kLANES);
}

Invocation::~Invocation() = default;

u32 Invocation::Run(const Resources& inRes, u32 inLaneMask)
{
	const Program::Impl& p = *Source->Data;
	Word* R = Regs.data();
	Word* m = MemoryWords.data();
	const u32 memoryScalars = p.MemoryScalars;
	const bool fragment = Source->Stage == Program::Stage::eFRAGMENT;

	for (const auto& [mem, reg, scalars] : p.Initializers)
	{
		for (u32 s = 0; s < scalars; ++s)
		{
			for (int l = 0; l < kLANES; ++l)
			{
				m[(mem + s) * kLANES + l] = R[reg + s * kLANES + l];
			}
		}
	}

	u16 block[kLANES], previous[kLANES] = {kDONE, kDONE, kDONE, kDONE};
	for (int l = 0; l < kLANES; ++l)
	{
		block[l] = (inLaneMask >> l) & 1 ? 0 : kDONE;
	}
	u32 discarded = 0;
	Word* phiTemp = PhiTemp.data();

#define LANES \
	for (int l = 0; l < kLANES; ++l) \
		if (mask & (1u << l))
#define V(reg, s) R[(reg) + (s) * kLANES + l]

	for (;;)
	{
		u16 b = kDONE;
		for (int l = 0; l < kLANES; ++l)
		{
			b = std::min(b, block[l]);
		}
		if (b == kDONE)
		{
			break;
		}
		u32 mask = 0;
		for (int l = 0; l < kLANES; ++l)
		{
			if (block[l] == b)
			{
				mask |= 1u << l;
			}
		}
		const Block& blk = p.Blocks[b];

		// Phis: read all, then write (they may read each other's previous values).
		if (blk.PhiFirst != blk.PhiEnd)
		{
			u32 t = 0;
			for (u32 i = blk.PhiFirst; i < blk.PhiEnd; ++i)
			{
				const Phi& phi = p.Phis[i];
				LANES
				{
					for (u32 k = 0; k < phi.Count; ++k)
					{
						if (p.Extra[phi.Extra + 2 * k + 1] != previous[l])
						{
							continue;
						}
						const u32 src = p.Extra[phi.Extra + 2 * k];
						for (u32 s = 0; s < phi.Scalars; ++s)
						{
							phiTemp[(t + s) * kLANES + l] = V(src, s);
						}
						break;
					}
				}
				t += phi.Scalars;
			}
			t = 0;
			for (u32 i = blk.PhiFirst; i < blk.PhiEnd; ++i)
			{
				const Phi& phi = p.Phis[i];
				LANES for (u32 s = 0; s < phi.Scalars; ++s) V(phi.Dst, s) = phiTemp[(t + s) * kLANES + l];
				t += phi.Scalars;
			}
		}

		for (u32 ip = blk.First; ip < blk.End; ++ip)
		{
			const Instr& in = p.Code[ip];
			const u32 d = in.Dst, a = in.A, bb = in.B, c = in.C, n = in.N;
			switch (in.Op)
			{
			// --- memory ---
			case spv::OpAccessChain:
				LANES
				{
					u32 offset = R[a + l].U + in.M;
					for (u32 k = 0; k < in.Count; ++k)
					{
						offset += u32(R[p.Extra[in.Extra + 2 * k] + l].I) * p.Extra[in.Extra + 2 * k + 1];
					}
					R[d + l].U = offset;
				}
				break;
			case spv::OpLoad:
				switch (Space(in.M))
				{
				case Space::eMEMORY:
					LANES
					{
						const u32 ptr = R[a + l].U;
						for (u32 s = 0; s < n; ++s)
						{
							V(d, s) = ptr + s < memoryScalars ? m[(ptr + s) * kLANES + l] : U(0);
						}
					}
					break;
				case Space::eUNIFORM:
				case Space::eSTORAGE:
				{
					const Resources::Buffer& buf = Space(in.M) == Space::eUNIFORM ? inRes.Uniforms[in.B]
					                                                              : inRes.Storage[in.B];
					LANES
					{
						const u32 base = R[a + l].U;
						for (u32 s = 0; s < in.Count; ++s)
						{
							const usize at = usize(base) + p.Extra[in.Extra + s];
							Word v{.U = 0};
							if (buf.Data && at + 4 <= buf.Size)
							{
								std::memcpy(&v, buf.Data + at, 4);
							}
							V(d, s) = v;
						}
					}
					break;
				}
				case Space::eBINDING:
					LANES R[d + l].U = in.B + R[a + l].U;
					break;
				}
				break;
			case spv::OpStore:
				LANES
				{
					const u32 ptr = R[a + l].U;
					for (u32 s = 0; s < n; ++s)
					{
						if (ptr + s < memoryScalars)
						{
							m[(ptr + s) * kLANES + l] = V(bb, s);
						}
					}
				}
				break;
			case spv::OpCopyMemory:
				LANES
				{
					const u32 dst = R[a + l].U, src = R[bb + l].U;
					for (u32 s = 0; s < n; ++s)
					{
						if (dst + s < memoryScalars && src + s < memoryScalars)
						{
							m[(dst + s) * kLANES + l] = m[(src + s) * kLANES + l];
						}
					}
				}
				break;
			case spv::OpCopyObject:
				LANES for (u32 s = 0; s < std::max(n, 1u); ++s) V(d, s) = V(a, s);
				break;

			// --- composites ---
			case spv::OpCompositeConstruct:
			{
				u32 s0 = 0;
				for (u32 k = 0; k < in.Count; ++k)
				{
					const u32 src = p.Extra[in.Extra + 2 * k], size = p.Extra[in.Extra + 2 * k + 1];
					LANES for (u32 s = 0; s < size; ++s) V(d, s0 + s) = V(src, s);
					s0 += size;
				}
				break;
			}
			case spv::OpCompositeExtract:
				LANES for (u32 s = 0; s < n; ++s) V(d, s) = V(a, in.M + s);
				break;
			case spv::OpCompositeInsert:
				LANES
				{
					for (u32 s = 0; s < n; ++s)
					{
						V(d, s) = V(a, s);
					}
					for (u32 s = 0; s < c; ++s)
					{
						V(d, in.M + s) = V(bb, s);
					}
				}
				break;
			case spv::OpVectorShuffle:
				LANES for (u32 s = 0; s < n; ++s)
				{
					const u32 k = p.Extra[in.Extra + s];
					V(d, s) = k == kNONE ? U(0) : k < in.M ? V(a, k) : V(bb, k - in.M);
				}
				break;
			case spv::OpVectorExtractDynamic:
				LANES
				{
					const u32 k = R[bb + l].U;
					V(d, 0) = k < in.M ? V(a, k) : U(0);
				}
				break;
			case spv::OpVectorInsertDynamic:
				LANES
				{
					const u32 k = R[c + l].U;
					for (u32 s = 0; s < n; ++s)
					{
						V(d, s) = V(a, s);
					}
					if (k < n)
					{
						V(d, k) = V(bb, 0);
					}
				}
				break;
			case spv::OpTranspose:
			{ // result: rows = in.m (source columns), columns = n / rows
				const u32 rows = in.M, cols = n / rows;
				LANES for (u32 col = 0; col < cols; ++col) for (u32 r = 0; r < rows; ++r)
					V(d, col * rows + r) = V(a, r * cols + col);
				break;
			}
			case spv::OpSelect:
				LANES for (u32 s = 0; s < n; ++s) V(d, s) = V(a, in.M == 1 ? 0 : s).U ? V(bb, s) : V(c, s);
				break;

				// --- one operand ---
#define UNARY(OP, EXPR) \
	case spv::OP: \
		LANES for (u32 s = 0; s < n; ++s) \
		{ \
			const Word x = V(a, s); \
			V(d, s) = EXPR; \
		} \
		break;
				UNARY(OpFNegate, F(-x.F))
				UNARY(OpSNegate, U(0u - x.U))
				UNARY(OpNot, U(~x.U))
				UNARY(OpLogicalNot, B(!x.U))
				UNARY(OpConvertFToS, I(FloatToInt(x.F)))
				UNARY(OpConvertFToU, U(FloatToUint(x.F)))
				UNARY(OpConvertSToF, F(float(x.I)))
				UNARY(OpConvertUToF, F(float(x.U)))
				UNARY(OpBitcast, x)
				UNARY(OpUConvert, x)
				UNARY(OpSConvert, x)
				UNARY(OpFConvert, x)
				UNARY(OpQuantizeToF16, F(glm::unpackHalf1x16(glm::packHalf1x16(x.F))))
				UNARY(OpIsNan, B(std::isnan(x.F)))
				UNARY(OpIsInf, B(std::isinf(x.F)))
#undef UNARY
			case spv::OpAny:
				LANES
				{
					bool r = false;
					for (u32 s = 0; s < in.M; ++s)
					{
						r |= V(a, s).U != 0;
					}
					V(d, 0) = B(r);
				}
				break;
			case spv::OpAll:
				LANES
				{
					bool r = true;
					for (u32 s = 0; s < in.M; ++s)
					{
						r &= V(a, s).U != 0;
					}
					V(d, 0) = B(r);
				}
				break;

			// Derivatives: lanes are (x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1).
			case spv::OpDPdx:
			case spv::OpDPdxFine:
			case spv::OpDPdxCoarse:
			case spv::OpDPdy:
			case spv::OpDPdyFine:
			case spv::OpDPdyCoarse:
			case spv::OpFwidth:
			case spv::OpFwidthFine:
			case spv::OpFwidthCoarse:
			{
				const bool dx = in.Op == spv::OpDPdx || in.Op == spv::OpDPdxFine || in.Op == spv::OpDPdxCoarse;
				const bool width = in.Op == spv::OpFwidth || in.Op == spv::OpFwidthFine || in.Op == spv::OpFwidthCoarse;
				for (u32 s = 0; s < n; ++s)
				{
					float v[kLANES];
					for (int l = 0; l < kLANES; ++l)
					{
						v[l] = V(a, s).F;
					}
					LANES
					{
						const float ddx = v[(l & 2) | 1] - v[l & 2], ddy = v[2 | (l & 1)] - v[l & 1];
						V(d, s) = F(!fragment ? 0.0f : width ? std::abs(ddx) + std::abs(ddy) : dx ? ddx : ddy);
					}
				}
				break;
			}

			// --- two operands ---
#define BINARY(OP, EXPR) \
	case spv::OP: \
		LANES for (u32 s = 0; s < n; ++s) \
		{ \
			const Word x = V(a, s), y = V(bb, s); \
			V(d, s) = EXPR; \
		} \
		break;
				BINARY(OpFAdd, F(x.F + y.F))
				BINARY(OpFSub, F(x.F - y.F))
				BINARY(OpFMul, F(x.F * y.F))
				BINARY(OpFDiv, F(x.F / y.F))
				BINARY(OpFMod, F(x.F - y.F * std::floor(x.F / y.F)))
				BINARY(OpFRem, F(std::fmod(x.F, y.F)))
				BINARY(OpIAdd, U(x.U + y.U))
				BINARY(OpISub, U(x.U - y.U))
				BINARY(OpIMul, U(x.U * y.U))
				BINARY(OpSDiv, I(y.I == 0 || (y.I == -1 && x.I == std::numeric_limits<i32>::min()) ? 0 : x.I / y.I))
				BINARY(OpUDiv, U(y.U == 0 ? 0 : x.U / y.U))
				BINARY(OpSRem, I(y.I == 0 || y.I == -1 ? 0 : x.I % y.I))
				BINARY(OpSMod, I(y.I == 0 || y.I == -1 ? 0 : ((x.I % y.I) + y.I) % y.I))
				BINARY(OpUMod, U(y.U == 0 ? 0 : x.U % y.U))
				BINARY(OpShiftLeftLogical, U(x.U << (y.U & 31)))
				BINARY(OpShiftRightLogical, U(x.U >> (y.U & 31)))
				BINARY(OpShiftRightArithmetic, I(x.I >> (y.U & 31)))
				BINARY(OpBitwiseAnd, U(x.U & y.U))
				BINARY(OpBitwiseOr, U(x.U | y.U))
				BINARY(OpBitwiseXor, U(x.U ^ y.U))
				BINARY(OpLogicalAnd, B(x.U && y.U))
				BINARY(OpLogicalOr, B(x.U || y.U))
				BINARY(OpLogicalEqual, B((x.U != 0) == (y.U != 0)))
				BINARY(OpLogicalNotEqual, B((x.U != 0) != (y.U != 0)))
				BINARY(OpIEqual, B(x.U == y.U))
				BINARY(OpINotEqual, B(x.U != y.U))
				BINARY(OpSLessThan, B(x.I < y.I))
				BINARY(OpSLessThanEqual, B(x.I <= y.I))
				BINARY(OpSGreaterThan, B(x.I > y.I))
				BINARY(OpSGreaterThanEqual, B(x.I >= y.I))
				BINARY(OpULessThan, B(x.U < y.U))
				BINARY(OpULessThanEqual, B(x.U <= y.U))
				BINARY(OpUGreaterThan, B(x.U > y.U))
				BINARY(OpUGreaterThanEqual, B(x.U >= y.U))
				BINARY(OpFOrdEqual, B(x.F == y.F))
				BINARY(OpFOrdNotEqual, B(x.F != y.F && !std::isnan(x.F) && !std::isnan(y.F)))
				BINARY(OpFOrdLessThan, B(x.F < y.F))
				BINARY(OpFOrdLessThanEqual, B(x.F <= y.F))
				BINARY(OpFOrdGreaterThan, B(x.F > y.F))
				BINARY(OpFOrdGreaterThanEqual, B(x.F >= y.F))
				BINARY(OpFUnordEqual, B(!(x.F != y.F)))
				BINARY(OpFUnordNotEqual, B(x.F != y.F))
				BINARY(OpFUnordLessThan, B(!(x.F >= y.F)))
				BINARY(OpFUnordLessThanEqual, B(!(x.F > y.F)))
				BINARY(OpFUnordGreaterThan, B(!(x.F <= y.F)))
				BINARY(OpFUnordGreaterThanEqual, B(!(x.F < y.F)))
#undef BINARY

			// --- linear algebra (column-major) ---
			case spv::OpVectorTimesScalar:
			case spv::OpMatrixTimesScalar:
				LANES
				{
					const float k = V(bb, 0).F;
					for (u32 s = 0; s < n; ++s)
					{
						V(d, s) = F(V(a, s).F * k);
					}
				}
				break;
			case spv::OpDot:
				LANES
				{
					float sum = 0.0f;
					for (u32 s = 0; s < in.M; ++s)
					{
						sum += V(a, s).F * V(bb, s).F;
					}
					V(d, 0) = F(sum);
				}
				break;
			case spv::OpMatrixTimesVector:
			{ // n rows, in.m columns
				LANES
				{
					float r[4] = {};
					for (u32 col = 0; col < in.M; ++col)
					{
						const float v = V(bb, col).F;
						for (u32 row = 0; row < n && row < 4; ++row)
						{
							r[row] += V(a, col * n + row).F * v;
						}
					}
					for (u32 row = 0; row < n && row < 4; ++row)
					{
						V(d, row) = F(r[row]);
					}
				}
				break;
			}
			case spv::OpVectorTimesMatrix: // in.m rows, n columns
				LANES for (u32 col = 0; col < n; ++col)
				{
					float sum = 0.0f;
					for (u32 row = 0; row < in.M; ++row)
					{
						sum += V(a, row).F * V(bb, col * in.M + row).F;
					}
					V(d, col) = F(sum);
				}
				break;
			case spv::OpMatrixTimesMatrix:
			{ // (c rows x in.m) * (in.m x cols)
				const u32 rows = c, inner = in.M, cols = n / rows;
				LANES
				{
					float r[16];
					for (u32 col = 0; col < cols; ++col)
					{
						for (u32 row = 0; row < rows; ++row)
						{
							float sum = 0.0f;
							for (u32 k = 0; k < inner; ++k)
							{
								sum += V(a, k * rows + row).F * V(bb, col * inner + k).F;
							}
							r[col * rows + row] = sum;
						}
					}
					for (u32 s = 0; s < n && s < 16; ++s)
					{
						V(d, s) = F(r[s]);
					}
				}
				break;
			}
			case spv::OpOuterProduct:
			{ // in.m rows
				const u32 rows = in.M, cols = n / rows;
				LANES for (u32 col = 0; col < cols; ++col) for (u32 row = 0; row < rows; ++row)
					V(d, col * rows + row) = F(V(a, row).F * V(bb, col).F);
				break;
			}

			// --- images ---
			case spv::OpImageSampleImplicitLod:
			{
				const u32 lodReg = p.Extra[in.Extra], biasReg = p.Extra[in.Extra + 1];
				const u32 gradX = p.Extra[in.Extra + 2], gradY = p.Extra[in.Extra + 3];
				const bool dref = in.M & kSAMPLE_DREF, proj = in.M & kSAMPLE_PROJ, arrayed = in.M & kSAMPLE_ARRAYED;
				if (in.M & kSAMPLE_CUBE)
				{
					LANES
					{
						const u32 slot = R[a + l].U;
						const SwTexture* tex = slot < kMAX_BINDINGS ? inRes.Textures[slot] : nullptr;
						glm::vec4 result(0.0f, 0.0f, 0.0f, 1.0f);
						if (tex && tex->Layers == 6)
						{
							result = SampleCube(*tex,
							                    {R[bb + l].F, R[bb + kLANES + l].F, R[bb + 2 * kLANES + l].F},
							                    R[lodReg + l].F);
						}
						for (u32 s = 0; s < n; ++s)
						{
							V(d, s) = F(result[int(s)]);
						}
					}
					break;
				}
				// Coordinates of all lanes (derivatives need the whole quad).
				glm::vec2 uv[kLANES];
				float layer[kLANES], ref[kLANES];
				for (int l = 0; l < kLANES; ++l)
				{
					uv[l] = {R[bb + l].F, R[bb + kLANES + l].F};
					layer[l] = arrayed ? R[bb + 2 * kLANES + l].F : 0.0f;
					ref[l] = dref ? R[c + l].F : 0.0f;
					if (proj)
					{ // last coordinate divides
						const float q = R[bb + (arrayed ? 3 : 2) * kLANES + l].F;
						uv[l] /= q;
						ref[l] /= q;
					}
				}
				LANES
				{
					const u32 slot = R[a + l].U;
					const SwTexture* tex = slot < kMAX_BINDINGS ? inRes.Textures[slot] : nullptr;
					const SwSampler* smp = slot < kMAX_BINDINGS ? inRes.Samplers[slot] : nullptr;
					glm::vec4 result(0.0f, 0.0f, 0.0f, 1.0f);
					if (tex && smp)
					{
						glm::vec2 ddx(0.0f), ddy(0.0f);
						if (in.M & kSAMPLE_GRAD)
						{
							ddx = {R[gradX + l].F, R[gradX + kLANES + l].F};
							ddy = {R[gradY + l].F, R[gradY + kLANES + l].F};
						}
						else if (fragment)
						{
							ddx = uv[(l & 2) | 1] - uv[l & 2];
							ddy = uv[2 | (l & 1)] - uv[l & 1];
						}
						const bool explicitLod = in.M & kSAMPLE_EXPLICIT_LOD;
						const float lod = explicitLod ? R[lodReg + l].F : 0.0f;
						const int layerIndex = int(std::floor(layer[l] + 0.5f));
						if (dref)
						{
							result.x = SampleCompare(*tex,
							                         *smp,
							                         uv[l],
							                         layerIndex,
							                         ref[l],
							                         ddx,
							                         ddy,
							                         explicitLod || !fragment,
							                         lod);
						}
						else if (explicitLod || (!fragment && !(in.M & kSAMPLE_GRAD)))
						{
							result = SampleLod(*tex, *smp, uv[l], layerIndex, lod);
						}
						else
						{
							const float bias = (in.M & kSAMPLE_BIAS) ? R[biasReg + l].F : 0.0f;
							result = SampleGrad(*tex, *smp, uv[l], layerIndex, ddx, ddy, bias);
						}
					}
					for (u32 s = 0; s < n; ++s)
					{
						V(d, s) = F(result[int(s)]);
					}
				}
				break;
			}
			case spv::OpImageFetch:
				LANES
				{
					const u32 slot = R[a + l].U;
					const SwTexture* tex = slot < kMAX_BINDINGS ? inRes.Textures[slot] : nullptr;
					glm::vec4 result(0.0f, 0.0f, 0.0f, 1.0f);
					if (tex)
					{
						const int mip = c == kNONE ? 0 : R[c + l].I;
						const int x = R[bb + l].I, y = R[bb + kLANES + l].I;
						const int layer = (in.M & kSAMPLE_ARRAYED) ? R[bb + 2 * kLANES + l].I : 0;
						if (mip >= 0 && mip < tex->Mips && x >= 0 && y >= 0 && x < tex->Width(mip)
						    && y < tex->Height(mip) && layer >= 0 && layer < tex->Layers)
						{
							result = tex->Fetch(mip, layer, x, y);
						}
					}
					for (u32 s = 0; s < n; ++s)
					{
						V(d, s) = F(result[int(s)]);
					}
				}
				break;
			case spv::OpImageQuerySizeLod:
			case spv::OpImageQuerySize:
				LANES
				{
					const u32 slot = R[a + l].U;
					const SwTexture* tex = slot < kMAX_BINDINGS ? inRes.Textures[slot] : nullptr;
					const int mip = bb == kNONE ? 0 : R[bb + l].I;
					const i32 size[3] = {tex ? tex->Width(mip) : 0, tex ? tex->Height(mip) : 0, tex ? tex->Layers : 0};
					for (u32 s = 0; s < n && s < 3; ++s)
					{
						V(d, s) = I(size[s]);
					}
				}
				break;
			case spv::OpImageQueryLevels:
				LANES
				{
					const u32 slot = R[a + l].U;
					const SwTexture* tex = slot < kMAX_BINDINGS ? inRes.Textures[slot] : nullptr;
					V(d, 0) = I(tex ? tex->Mips : 0);
				}
				break;

			// --- fragment ---
			case spv::OpDemoteToHelperInvocation:
				discarded |= mask;
				break;
			case spv::OpIsHelperInvocationEXT:
				LANES V(d, 0) = B((discarded >> l) & 1);
				break;

			default:
			{
				if (in.Op < kEXT_BASE)
				{
					break;
				}
				// --- GLSL.std.450 ---
#define EXT1(OP, EXPR) \
	case GLSLstd450##OP: \
		LANES for (u32 s = 0; s < n; ++s) \
		{ \
			const Word x = V(a, s); \
			V(d, s) = EXPR; \
		} \
		break;
#define EXT2(OP, EXPR) \
	case GLSLstd450##OP: \
		LANES for (u32 s = 0; s < n; ++s) \
		{ \
			const Word x = V(a, s), y = V(bb, s); \
			V(d, s) = EXPR; \
		} \
		break;
#define EXT3(OP, EXPR) \
	case GLSLstd450##OP: \
		LANES for (u32 s = 0; s < n; ++s) \
		{ \
			const Word x = V(a, s), y = V(bb, s), z = V(c, s); \
			V(d, s) = EXPR; \
		} \
		break;
				switch (in.Op - kEXT_BASE)
				{
					EXT1(Round, F(std::round(x.F)))
					EXT1(RoundEven, F(std::nearbyint(x.F)))
					EXT1(Trunc, F(std::trunc(x.F)))
					EXT1(FAbs, F(std::abs(x.F)))
					EXT1(SAbs, I(x.I < 0 ? i32(0u - x.U) : x.I))
					EXT1(FSign, F(Sign(x.F)))
					EXT1(SSign, I(x.I > 0 ? 1 : x.I < 0 ? -1 : 0))
					EXT1(Floor, F(std::floor(x.F)))
					EXT1(Ceil, F(std::ceil(x.F)))
					EXT1(Fract, F(x.F - std::floor(x.F)))
					EXT1(Radians, F(glm::radians(x.F)))
					EXT1(Degrees, F(glm::degrees(x.F)))
					EXT1(Sin, F(std::sin(x.F)))
					EXT1(Cos, F(std::cos(x.F)))
					EXT1(Tan, F(std::tan(x.F)))
					EXT1(Asin, F(std::asin(x.F)))
					EXT1(Acos, F(std::acos(x.F)))
					EXT1(Atan, F(std::atan(x.F)))
					EXT1(Sinh, F(std::sinh(x.F)))
					EXT1(Cosh, F(std::cosh(x.F)))
					EXT1(Tanh, F(std::tanh(x.F)))
					EXT1(Asinh, F(std::asinh(x.F)))
					EXT1(Acosh, F(std::acosh(x.F)))
					EXT1(Atanh, F(std::atanh(x.F)))
					EXT2(Atan2, F(std::atan2(x.F, y.F)))
					EXT2(Pow, F(std::pow(x.F, y.F)))
					EXT1(Exp, F(std::exp(x.F)))
					EXT1(Log, F(std::log(x.F)))
					EXT1(Exp2, F(std::exp2(x.F)))
					EXT1(Log2, F(std::log2(x.F)))
					EXT1(Sqrt, F(std::sqrt(x.F)))
					EXT1(InverseSqrt, F(1.0f / std::sqrt(x.F)))
					EXT2(FMin, F(std::min(x.F, y.F)))
					EXT2(UMin, U(std::min(x.U, y.U)))
					EXT2(SMin, I(std::min(x.I, y.I)))
					EXT2(FMax, F(std::max(x.F, y.F)))
					EXT2(UMax, U(std::max(x.U, y.U)))
					EXT2(SMax, I(std::max(x.I, y.I)))
					EXT2(NMin, F(std::fmin(x.F, y.F)))
					EXT2(NMax, F(std::fmax(x.F, y.F)))
					EXT3(FClamp, F(std::min(std::max(x.F, y.F), z.F)))
					EXT3(NClamp, F(std::fmin(std::fmax(x.F, y.F), z.F)))
					EXT3(UClamp, U(std::min(std::max(x.U, y.U), z.U)))
					EXT3(SClamp, I(std::min(std::max(x.I, y.I), z.I)))
					EXT3(FMix, F(x.F * (1.0f - z.F) + y.F * z.F))
					EXT2(Step, F(y.F < x.F ? 0.0f : 1.0f))
					EXT3(SmoothStep,
					     F(
							 [&]
							 {
								 float t = std::clamp((z.F - x.F) / (y.F - x.F), 0.0f, 1.0f);
								 return t * t * (3.0f - 2.0f * t);
							 }()))
					EXT3(Fma, F(x.F * y.F + z.F))
					EXT2(Ldexp, F(std::ldexp(x.F, y.I)))
				case GLSLstd450Length:
					LANES
					{
						float sum = 0.0f;
						for (u32 s = 0; s < in.M; ++s)
						{
							sum += V(a, s).F * V(a, s).F;
						}
						V(d, 0) = F(std::sqrt(sum));
					}
					break;
				case GLSLstd450Distance:
					LANES
					{
						float sum = 0.0f;
						for (u32 s = 0; s < in.M; ++s)
						{
							const float t = V(a, s).F - V(bb, s).F;
							sum += t * t;
						}
						V(d, 0) = F(std::sqrt(sum));
					}
					break;
				case GLSLstd450Normalize:
					LANES
					{
						float sum = 0.0f;
						for (u32 s = 0; s < n; ++s)
						{
							sum += V(a, s).F * V(a, s).F;
						}
						const float inv = 1.0f / std::sqrt(sum);
						for (u32 s = 0; s < n; ++s)
						{
							V(d, s) = F(V(a, s).F * inv);
						}
					}
					break;
				case GLSLstd450Cross:
					LANES
					{
						const glm::vec3 x(V(a, 0).F, V(a, 1).F, V(a, 2).F), y(V(bb, 0).F, V(bb, 1).F, V(bb, 2).F);
						const glm::vec3 r = glm::cross(x, y);
						for (int s = 0; s < 3; ++s)
						{
							V(d, s) = F(r[s]);
						}
					}
					break;
				case GLSLstd450FaceForward: // N, I, Nref
					LANES
					{
						float dot = 0.0f;
						for (u32 s = 0; s < n; ++s)
						{
							dot += V(c, s).F * V(bb, s).F;
						}
						for (u32 s = 0; s < n; ++s)
						{
							V(d, s) = F(dot < 0.0f ? V(a, s).F : -V(a, s).F);
						}
					}
					break;
				case GLSLstd450Reflect: // I, N
					LANES
					{
						float dot = 0.0f;
						for (u32 s = 0; s < n; ++s)
						{
							dot += V(bb, s).F * V(a, s).F;
						}
						for (u32 s = 0; s < n; ++s)
						{
							V(d, s) = F(V(a, s).F - 2.0f * dot * V(bb, s).F);
						}
					}
					break;
				case GLSLstd450Refract: // I, N, eta
					LANES
					{
						float dot = 0.0f;
						for (u32 s = 0; s < n; ++s)
						{
							dot += V(bb, s).F * V(a, s).F;
						}
						const float eta = V(c, 0).F;
						const float k = 1.0f - eta * eta * (1.0f - dot * dot);
						for (u32 s = 0; s < n; ++s)
						{
							V(d, s) = F(k < 0.0f ? 0.0f : eta * V(a, s).F - (eta * dot + std::sqrt(k)) * V(bb, s).F);
						}
					}
					break;
				case GLSLstd450Determinant:
				case GLSLstd450MatrixInverse:
				{
					const u32 size = in.Op - kEXT_BASE == GLSLstd450Determinant
					                     ? u32(std::lround(std::sqrt(double(in.M))))
					                     : u32(std::lround(std::sqrt(double(n))));
					LANES
					{
						glm::mat4 m(1.0f);
						for (u32 col = 0; col < size; ++col)
						{
							for (u32 row = 0; row < size; ++row)
							{
								m[int(col)][int(row)] = V(a, col * size + row).F;
							}
						}
						if (in.Op - kEXT_BASE == GLSLstd450Determinant)
						{
							V(d, 0) = F(size == 2   ? glm::determinant(glm::mat2(m))
							            : size == 3 ? glm::determinant(glm::mat3(m))
							                        : glm::determinant(m));
						}
						else
						{
							glm::mat4 inv = size == 2   ? glm::mat4(glm::inverse(glm::mat2(m)))
							                : size == 3 ? glm::mat4(glm::inverse(glm::mat3(m)))
							                            : glm::inverse(m);
							for (u32 col = 0; col < size; ++col)
							{
								for (u32 row = 0; row < size; ++row)
								{
									V(d, col * size + row) = F(inv[int(col)][int(row)]);
								}
							}
						}
					}
					break;
				}
				case GLSLstd450PackHalf2x16:
					LANES V(d, 0) = U(glm::packHalf2x16({V(a, 0).F, V(a, 1).F}));
					break;
				case GLSLstd450UnpackHalf2x16:
					LANES
					{
						const glm::vec2 v = glm::unpackHalf2x16(V(a, 0).U);
						V(d, 0) = F(v.x);
						V(d, 1) = F(v.y);
					}
					break;
				case GLSLstd450PackUnorm4x8:
					LANES V(d, 0) = U(glm::packUnorm4x8({V(a, 0).F, V(a, 1).F, V(a, 2).F, V(a, 3).F}));
					break;
				case GLSLstd450UnpackUnorm4x8:
					LANES
					{
						const glm::vec4 v = glm::unpackUnorm4x8(V(a, 0).U);
						for (int s = 0; s < 4; ++s)
						{
							V(d, s) = F(v[s]);
						}
					}
					break;
				default:
					break;
				}
#undef EXT1
#undef EXT2
#undef EXT3
				break;
			}
			}
		}

		// Terminator: where each lane goes next.
		LANES
		{
			previous[l] = b;
			switch (blk.Term)
			{
			case Term::eBRANCH:
				block[l] = blk.Target;
				break;
			case Term::eCONDITIONAL:
				block[l] = R[blk.Cond + l].U ? blk.Target : blk.Other;
				break;
			case Term::eSWITCH:
			{
				const u32 selector = R[blk.Cond + l].U;
				block[l] = blk.Target;
				for (u32 k = 0; k < blk.CaseCount; ++k)
				{
					if (p.Cases[blk.CaseFirst + k].first == selector)
					{
						block[l] = p.Cases[blk.CaseFirst + k].second;
						break;
					}
				}
				break;
			}
			case Term::eRETURN:
				block[l] = kDONE;
				break;
			case Term::eKILL:
				block[l] = kDONE;
				discarded |= 1u << l;
				break;
			}
		}
	}
#undef LANES
#undef V
	return discarded;
}

} // namespace sw
