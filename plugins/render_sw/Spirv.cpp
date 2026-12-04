#include "Spirv.h"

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

namespace sw {

namespace {

constexpr uint32_t kNone = UINT32_MAX;
constexpr uint32_t kExtBase = 0x10000;   // Instr::op for GLSL.std.450 instructions: kExtBase + op
constexpr uint16_t kDone = 0xFFFF;

enum class Kind : uint8_t {
    Void, Bool, Int, Float, Vector, Matrix, Array, RuntimeArray, Struct, Pointer, Image, SampledImage, Sampler,
    Function, Other,
};

struct Type {
    Kind kind = Kind::Other;
    uint32_t scalars = 0;   // flattened scalar count of a value of this type
    uint32_t element = 0;   // vector/matrix/array element, pointer pointee, sampled image's image
    uint32_t count = 0;     // vector size, matrix columns, array length
    bool isSigned = false;
    uint32_t storage = 0;   // pointer storage class
    std::vector<uint32_t> members;
    std::vector<uint32_t> memberScalar;   // flattened offset of each struct member
    uint32_t dim = 0;                     // image
    bool arrayed = false;
};

struct MemberDeco {
    uint32_t offset = 0;
    uint32_t matrixStride = 16;
    bool rowMajor = false;
    int builtIn = -1;
};

struct Deco {
    int location = -1;
    int binding = -1;
    int builtIn = -1;
    uint32_t arrayStride = 0;
    bool flat = false, noPerspective = false, block = false, bufferBlock = false;
    std::vector<MemberDeco> members;
};

// Where a pointer points. The per-lane value in the register is the dynamic part:
// a scalar index into invocation memory, a byte offset into a buffer, or a binding slot.
enum class Space : uint8_t { Memory, Uniform, Storage, Binding };

struct Pointer {
    Space space = Space::Memory;
    uint32_t buffer = 0;        // binding slot for Uniform/Storage/Binding
    uint32_t pointee = 0;       // type id
    uint32_t matrixStride = 16; // layout of the pointee (buffers)
    bool rowMajor = false;
    uint32_t vectorStride = 4;  // bytes between vector components (4, or matrixStride in a row-major column)
};

struct Instr {
    uint32_t op = 0;
    uint32_t dst = 0;    // result register
    uint32_t n = 0;      // result scalars
    uint32_t a = 0, b = 0, c = 0;
    uint32_t m = 0;      // op specific
    uint32_t extra = 0;  // index into Impl::extra
    uint32_t count = 0;  // number of entries in extra
};

enum class Term : uint8_t { Branch, Conditional, Switch, Return, Kill };

struct Block {
    uint32_t phiFirst = 0, phiEnd = 0;   // in Impl::phis
    uint32_t first = 0, end = 0;         // in Impl::code
    Term term = Term::Return;
    uint32_t cond = 0;                   // register (condition or selector)
    uint16_t target = 0, other = 0;      // block indices
    uint32_t caseFirst = 0, caseCount = 0;
};

struct Phi {
    uint32_t dst = 0, scalars = 0;
    uint32_t extra = 0, count = 0;   // pairs (value register, predecessor block) in Impl::extra
};

// Image sampling flags (Instr::m).
constexpr uint32_t kSampleExplicitLod = 1, kSampleGrad = 2, kSampleBias = 4, kSampleDref = 8, kSampleProj = 16,
                   kSampleArrayed = 32;

} // namespace

struct Program::Impl {
    std::vector<Word> regTemplate;   // constants and static pointers filled in
    uint32_t memoryScalars = 0;
    std::vector<Block> blocks;
    std::vector<Instr> code;
    std::vector<Phi> phis;
    std::vector<uint32_t> extra;
    std::vector<std::pair<uint32_t, uint16_t>> cases;   // switch literal -> block
    // Variables with an initializer, set at the start of every run: (memory scalar, constant register, scalars).
    std::vector<std::array<uint32_t, 3>> initializers;
    uint32_t maxPhiScalars = 0;
};

namespace {

// ------------------------------------------------------------------------------------------------
// Loader
// ------------------------------------------------------------------------------------------------
class Loader {
public:
    Loader(const std::vector<uint32_t>& words, Program& program) : w(words), prog(program), impl(*program.impl) {}

    bool Load(std::string& error)
    {
        if (w.size() < 5 || w[0] != spv::MagicNumber) return Fail(error, "not a SPIR-V module");
        if (!FirstPass()) return Fail(error, m_error);
        if (!Declarations()) return Fail(error, m_error);
        if (!Body()) return Fail(error, m_error);
        return true;
    }

private:
    bool Fail(std::string& error, const std::string& message)
    {
        error = message;
        return false;
    }
    bool Error(std::string message)
    {
        if (m_error.empty()) m_error = std::move(message);
        return false;
    }

    template <typename F>
    void ForEach(F&& f)
    {
        for (size_t i = 5; i < w.size();) {
            const uint32_t count = w[i] >> 16;
            if (count == 0) break;
            f(spv::Op(w[i] & 0xFFFF), &w[i], count);
            i += count;
        }
    }

    // Decorations, names of extended sets, entry point.
    bool FirstPass()
    {
        bool ok = true;
        ForEach([&](spv::Op op, const uint32_t* in, uint32_t count) {
            switch (op) {
            case spv::OpCapability: {
                const auto cap = spv::Capability(in[1]);
                if (cap == spv::CapabilityFloat64 || cap == spv::CapabilityInt64 || cap == spv::CapabilityFloat16 ||
                    cap == spv::CapabilityInt16 || cap == spv::CapabilityInt8)
                    ok = Error(std::format("unsupported capability {}", spv::CapabilityToString(cap)));
                break;
            }
            case spv::OpExtInstImport:
                if (std::strcmp(reinterpret_cast<const char*>(&in[2]), "GLSL.std.450") == 0) m_glslSet = in[1];
                break;
            case spv::OpEntryPoint:
                if (m_entry == 0) {
                    const auto model = spv::ExecutionModel(in[1]);
                    if (model != spv::ExecutionModelVertex && model != spv::ExecutionModelFragment) {
                        ok = Error("only vertex and fragment shaders are supported");
                        break;
                    }
                    prog.stage = model == spv::ExecutionModelVertex ? Program::Stage::Vertex : Program::Stage::Fragment;
                    m_entry = in[2];
                }
                break;
            case spv::OpDecorate: {
                Deco& d = m_deco[in[1]];
                switch (spv::Decoration(in[2])) {
                case spv::DecorationLocation: d.location = int(in[3]); break;
                case spv::DecorationBinding: d.binding = int(in[3]); break;
                case spv::DecorationBuiltIn: d.builtIn = int(in[3]); break;
                case spv::DecorationArrayStride: d.arrayStride = in[3]; break;
                case spv::DecorationFlat: d.flat = true; break;
                case spv::DecorationNoPerspective: d.noPerspective = true; break;
                case spv::DecorationBlock: d.block = true; break;
                case spv::DecorationBufferBlock: d.bufferBlock = true; break;
                default: break;
                }
                break;
            }
            case spv::OpMemberDecorate: {
                Deco& d = m_deco[in[1]];
                if (d.members.size() <= in[2]) d.members.resize(in[2] + 1);
                MemberDeco& m = d.members[in[2]];
                switch (spv::Decoration(in[3])) {
                case spv::DecorationOffset: m.offset = in[4]; break;
                case spv::DecorationMatrixStride: m.matrixStride = in[4]; break;
                case spv::DecorationRowMajor: m.rowMajor = true; break;
                case spv::DecorationColMajor: m.rowMajor = false; break;
                case spv::DecorationBuiltIn: m.builtIn = int(in[4]); break;
                default: break;
                }
                break;
            }
            default: break;
            }
            (void)count;
        });
        if (m_entry == 0) return Error("no entry point");
        return ok;
    }

    uint32_t AllocRegs(uint32_t id, uint32_t scalars)
    {
        uint32_t reg = uint32_t(impl.regTemplate.size());
        impl.regTemplate.resize(impl.regTemplate.size() + size_t(std::max(scalars, 1u)) * kLanes, Word{.u = 0});
        m_reg[id] = reg;
        return reg;
    }

    uint32_t Reg(uint32_t id)
    {
        auto it = m_reg.find(id);
        if (it != m_reg.end()) return it->second;
        Error(std::format("use of undefined id %{}", id));
        return 0;
    }

    void SetConstant(uint32_t reg, uint32_t scalar, uint32_t value)
    {
        for (int l = 0; l < kLanes; ++l) impl.regTemplate[reg + scalar * kLanes + l].u = value;
    }

    Type& T(uint32_t id) { return m_types[id]; }
    uint32_t Scalars(uint32_t typeId) { return m_types[typeId].scalars; }

    // Numeric base of a (vector/matrix of) scalar type.
    const Type& Base(uint32_t typeId)
    {
        const Type* t = &m_types[typeId];
        while (t->kind == Kind::Vector || t->kind == Kind::Matrix) t = &m_types[t->element];
        return *t;
    }

    bool Declarations()
    {
        ForEach([&](spv::Op op, const uint32_t* in, uint32_t count) {
            switch (op) {
            case spv::OpTypeVoid: T(in[1]).kind = Kind::Void; break;
            case spv::OpTypeBool: T(in[1]) = {.kind = Kind::Bool, .scalars = 1}; break;
            case spv::OpTypeInt:
                if (in[2] != 32) Error("only 32-bit integers are supported");
                T(in[1]) = {.kind = Kind::Int, .scalars = 1, .isSigned = in[3] != 0};
                break;
            case spv::OpTypeFloat:
                if (in[2] != 32) Error("only 32-bit floats are supported");
                T(in[1]) = {.kind = Kind::Float, .scalars = 1};
                break;
            case spv::OpTypeVector:
                T(in[1]) = {.kind = Kind::Vector, .scalars = in[3], .element = in[2], .count = in[3]};
                break;
            case spv::OpTypeMatrix:
                T(in[1]) = {.kind = Kind::Matrix, .scalars = in[3] * Scalars(in[2]), .element = in[2], .count = in[3]};
                break;
            case spv::OpTypeArray: {
                const uint32_t length = ConstantU32(in[3]);
                T(in[1]) = {.kind = Kind::Array, .scalars = length * Scalars(in[2]), .element = in[2], .count = length};
                break;
            }
            case spv::OpTypeRuntimeArray: T(in[1]) = {.kind = Kind::RuntimeArray, .element = in[2]}; break;
            case spv::OpTypeStruct: {
                Type t{.kind = Kind::Struct};
                for (uint32_t i = 2; i < count; ++i) {
                    t.members.push_back(in[i]);
                    t.memberScalar.push_back(t.scalars);
                    t.scalars += Scalars(in[i]);
                }
                T(in[1]) = std::move(t);
                break;
            }
            case spv::OpTypePointer:
                T(in[1]) = {.kind = Kind::Pointer, .scalars = 1, .element = in[3], .storage = in[2]};
                break;
            case spv::OpTypeImage:
                T(in[1]) = {.kind = Kind::Image, .scalars = 1, .dim = in[3], .arrayed = in[5] != 0};
                if (in[3] == spv::DimCube) Error("cube map sampling is not supported");
                break;
            case spv::OpTypeSampledImage: {
                Type t = T(in[2]);
                t.kind = Kind::SampledImage;
                T(in[1]) = t;
                break;
            }
            case spv::OpTypeSampler: T(in[1]) = {.kind = Kind::Sampler, .scalars = 1}; break;
            case spv::OpTypeFunction: T(in[1]).kind = Kind::Function; break;
            case spv::OpConstant:
            case spv::OpSpecConstant: {
                uint32_t reg = AllocRegs(in[2], 1);
                SetConstant(reg, 0, in[3]);
                m_constants[in[2]] = in[3];
                break;
            }
            case spv::OpConstantTrue:
            case spv::OpConstantFalse:
            case spv::OpSpecConstantTrue:
            case spv::OpSpecConstantFalse: {
                uint32_t reg = AllocRegs(in[2], 1);
                SetConstant(reg, 0, op == spv::OpConstantTrue || op == spv::OpSpecConstantTrue ? 1 : 0);
                break;
            }
            case spv::OpConstantNull:
            case spv::OpUndef: AllocRegs(in[2], Scalars(in[1])); break;
            case spv::OpConstantComposite:
            case spv::OpSpecConstantComposite: {
                uint32_t reg = AllocRegs(in[2], Scalars(in[1]));
                uint32_t s = 0;
                for (uint32_t i = 3; i < count; ++i) {
                    const uint32_t src = Reg(in[i]), n = Scalars(m_typeOf[in[i]]);
                    for (uint32_t k = 0; k < n; ++k, ++s)
                        SetConstant(reg, s, impl.regTemplate[src + k * kLanes].u);
                }
                break;
            }
            case spv::OpVariable:
                if (spv::StorageClass(in[3]) != spv::StorageClassFunction) Variable(in);
                break;
            case spv::OpSpecConstantOp: Error("OpSpecConstantOp is not supported"); break;
            default: break;
            }
            if (spv::Op(op) == spv::OpConstant || op == spv::OpSpecConstant || op == spv::OpConstantTrue ||
                op == spv::OpConstantFalse || op == spv::OpSpecConstantTrue || op == spv::OpSpecConstantFalse ||
                op == spv::OpConstantNull || op == spv::OpUndef || op == spv::OpConstantComposite ||
                op == spv::OpSpecConstantComposite)
                m_typeOf[in[2]] = in[1];
        });
        return m_error.empty();
    }

    uint32_t ConstantU32(uint32_t id)
    {
        auto it = m_constants.find(id);
        if (it == m_constants.end()) {
            Error("array length or index is not a constant");
            return 0;
        }
        return it->second;
    }

    // Global or function variable: memory or resource. Its pointer value is static.
    void Variable(const uint32_t* in)
    {
        const uint32_t pointerType = in[1], id = in[2];
        const auto storage = spv::StorageClass(in[3]);
        const uint32_t pointee = T(pointerType).element;
        m_typeOf[id] = pointerType;
        const uint32_t reg = AllocRegs(id, 1);
        Pointer p{.pointee = pointee};
        const Deco& deco = m_deco[id];
        const Deco& typeDeco = m_deco[pointee];

        switch (storage) {
        case spv::StorageClassUniform:
        case spv::StorageClassStorageBuffer: {
            const bool storageBuffer = storage == spv::StorageClassStorageBuffer || typeDeco.bufferBlock;
            p.space = storageBuffer ? Space::Storage : Space::Uniform;
            const int base = storageBuffer ? int(kStorageBufferBindingBase) : int(kUniformBindingBase);
            p.buffer = uint32_t(std::max(deco.binding - base, 0));
            if (p.buffer >= kMaxBindings) Error("buffer binding out of range");
            break;
        }
        case spv::StorageClassUniformConstant: {
            p.space = Space::Binding;
            p.buffer = uint32_t(std::max(deco.binding - int(kTextureBindingBase), 0));
            uint32_t t = pointee;
            while (T(t).kind == Kind::Array) t = T(t).element;
            if (T(t).kind == Kind::Image) Error("storage images and separate textures are not supported");
            else if (T(t).kind == Kind::Sampler) Error("separate samplers are not supported (use sampler2D)");
            break;
        }
        case spv::StorageClassPushConstant: Error("push constants are not supported"); break;
        case spv::StorageClassWorkgroup: Error("shared memory is not supported"); break;
        default: {   // Input, Output, Private, Function: invocation memory
            const uint32_t base = impl.memoryScalars;
            impl.memoryScalars += std::max(Scalars(pointee), 1u);
            SetConstant(reg, 0, base);
            if (in[0] >> 16 > 4) {   // initializer
                const uint32_t init = in[4];
                impl.initializers.push_back({base, Reg(init), Scalars(pointee)});
            }
            if (storage == spv::StorageClassInput || storage == spv::StorageClassOutput)
                InterfaceVariable(storage == spv::StorageClassInput, id, pointee, base);
            break;
        }
        }
        m_pointers[id] = p;
    }

    void InterfaceVariable(bool input, uint32_t id, uint32_t type, uint32_t base)
    {
        const Deco& deco = m_deco[id];
        auto builtIn = [&](int which, uint32_t offset) {
            switch (spv::BuiltIn(which)) {
            case spv::BuiltInPosition: prog.position = offset; break;
            case spv::BuiltInFragCoord: prog.fragCoord = offset; break;
            case spv::BuiltInFrontFacing: prog.frontFacing = offset; break;
            case spv::BuiltInVertexIndex: prog.vertexIndex = offset; break;
            case spv::BuiltInInstanceIndex: prog.instanceIndex = offset; break;
            case spv::BuiltInFragDepth: prog.fragDepth = offset; break;
            case spv::BuiltInPointSize:
            case spv::BuiltInClipDistance:
            case spv::BuiltInCullDistance: break;   // written but not used
            default: Error(std::format("unsupported builtin {}", spv::BuiltInToString(spv::BuiltIn(which))));
            }
        };
        if (deco.builtIn >= 0) {
            builtIn(deco.builtIn, base);
            return;
        }
        const Deco& typeDeco = m_deco[type];
        if (T(type).kind == Kind::Struct && !typeDeco.members.empty() && typeDeco.members[0].builtIn >= 0) {
            for (size_t m = 0; m < typeDeco.members.size(); ++m)
                if (typeDeco.members[m].builtIn >= 0) builtIn(typeDeco.members[m].builtIn, base + T(type).memberScalar[m]);
            return;
        }
        if (deco.location < 0) return;
        Interface itf{.location = uint32_t(deco.location),
                      .memOffset = base,
                      .scalars = Scalars(type),
                      .isInt = Base(type).kind == Kind::Int,
                      .flat = deco.flat || Base(type).kind == Kind::Int,
                      .noPerspective = deco.noPerspective};
        (input ? prog.inputs : prog.outputs).push_back(itf);
    }

    // Byte offsets of every scalar of `type` stored in a buffer (std140/std430 decorations).
    void BufferPlan(uint32_t type, uint32_t matrixStride, bool rowMajor, uint32_t vectorStride, uint32_t base,
                    std::vector<uint32_t>& out)
    {
        const Type& t = T(type);
        switch (t.kind) {
        case Kind::Bool:
        case Kind::Int:
        case Kind::Float: out.push_back(base); break;
        case Kind::Vector:
            for (uint32_t i = 0; i < t.count; ++i) out.push_back(base + i * vectorStride);
            break;
        case Kind::Matrix: {
            const uint32_t rows = T(t.element).count;
            for (uint32_t c = 0; c < t.count; ++c)
                for (uint32_t r = 0; r < rows; ++r)
                    out.push_back(base + (rowMajor ? r * matrixStride + c * 4 : c * matrixStride + r * 4));
            break;
        }
        case Kind::Array:
            for (uint32_t i = 0; i < t.count; ++i)
                BufferPlan(t.element, matrixStride, rowMajor, 4, base + i * m_deco[type].arrayStride, out);
            break;
        case Kind::Struct: {
            const Deco& d = m_deco[type];
            for (size_t m = 0; m < t.members.size(); ++m) {
                MemberDeco md = m < d.members.size() ? d.members[m] : MemberDeco{};
                BufferPlan(t.members[m], md.matrixStride, md.rowMajor, 4, base + md.offset, out);
            }
            break;
        }
        default: Error("cannot load this type from a buffer");
        }
    }

    uint32_t PushExtra(std::initializer_list<uint32_t> values)
    {
        uint32_t at = uint32_t(impl.extra.size());
        impl.extra.insert(impl.extra.end(), values);
        return at;
    }

    // ---------------------------------------------------------------------------------------------
    // Function body
    // ---------------------------------------------------------------------------------------------
    struct RawBlock {
        uint32_t label = 0;
        std::vector<size_t> instructions;   // word offsets, terminator last
        uint32_t merge = 0, continueTarget = 0;
        std::vector<uint32_t> successors;
    };

    bool Body()
    {
        // Collect the blocks of the entry point. Other functions must have been inlined.
        std::vector<RawBlock> raw;
        bool inEntry = false;
        for (size_t i = 5; i < w.size();) {
            const uint32_t count = w[i] >> 16;
            if (count == 0) break;
            const auto op = spv::Op(w[i] & 0xFFFF);
            if (op == spv::OpFunction) {
                inEntry = w[i + 2] == m_entry;
            } else if (op == spv::OpFunctionEnd) {
                inEntry = false;
            } else if (inEntry) {
                if (op == spv::OpLabel) {
                    raw.push_back({.label = w[i + 1]});
                } else if (op == spv::OpFunctionCall) {
                    return Error("function calls are not supported (the shader was not fully inlined)");
                } else if (!raw.empty()) {
                    RawBlock& b = raw.back();
                    b.instructions.push_back(i);
                    switch (op) {
                    case spv::OpSelectionMerge: b.merge = w[i + 1]; break;
                    case spv::OpLoopMerge:
                        b.merge = w[i + 1];
                        b.continueTarget = w[i + 2];
                        break;
                    case spv::OpBranch: b.successors = {w[i + 1]}; break;
                    case spv::OpBranchConditional: b.successors = {w[i + 2], w[i + 3]}; break;
                    case spv::OpSwitch:
                        b.successors.push_back(w[i + 2]);
                        for (uint32_t k = 3; k + 1 < count; k += 2) b.successors.push_back(w[i + k + 1]);
                        break;
                    default: break;
                    }
                }
            }
            i += count;
        }
        if (raw.empty()) return Error("entry point has no body");

        // Structured order: reverse post-order, visiting merge and continue blocks first so they come
        // after the blocks of their construct. Lanes then always reconverge at merge blocks.
        std::unordered_map<uint32_t, size_t> byLabel;
        for (size_t i = 0; i < raw.size(); ++i) byLabel[raw[i].label] = i;
        std::vector<size_t> postOrder;
        std::vector<uint8_t> visited(raw.size(), 0);
        auto visit = [&](auto&& self, size_t b) -> void {
            visited[b] = 1;
            std::vector<uint32_t> next;
            if (raw[b].merge) next.push_back(raw[b].merge);
            if (raw[b].continueTarget) next.push_back(raw[b].continueTarget);
            for (auto it = raw[b].successors.rbegin(); it != raw[b].successors.rend(); ++it) next.push_back(*it);
            for (uint32_t label : next) {
                auto found = byLabel.find(label);
                if (found != byLabel.end() && !visited[found->second]) self(self, found->second);
            }
            postOrder.push_back(b);
        };
        visit(visit, 0);
        if (postOrder.size() >= kDone) return Error("too many blocks");
        std::vector<size_t> order(postOrder.rbegin(), postOrder.rend());
        for (size_t i = 0; i < order.size(); ++i) m_blockIndex[raw[order[i]].label] = uint16_t(i);

        // Registers of every result first (phis may refer to values defined later).
        for (size_t bi : order)
            for (size_t at : raw[bi].instructions) {
                bool hasResult = false, hasType = false;
                spv::HasResultAndType(spv::Op(w[at] & 0xFFFF), &hasResult, &hasType);
                if (!hasResult || !hasType) continue;
                const uint32_t type = w[at + 1], id = w[at + 2];
                m_typeOf[id] = type;
                if (spv::Op(w[at] & 0xFFFF) == spv::OpVariable) Variable(&w[at]);
                else AllocRegs(id, Scalars(type));
            }

        impl.blocks.resize(order.size());
        for (size_t i = 0; i < order.size(); ++i)
            if (!DecodeBlock(raw[order[i]], impl.blocks[i])) return false;

        const Block& entry = impl.blocks[0];
        prog.isEmpty = impl.blocks.size() == 1 && entry.first == entry.end && entry.term == Term::Return;
        return m_error.empty();
    }

    uint16_t BlockIndex(uint32_t label)
    {
        auto it = m_blockIndex.find(label);
        if (it == m_blockIndex.end()) {
            Error("branch to an unreachable block");
            return 0;
        }
        return it->second;
    }

    bool DecodeBlock(const RawBlock& raw, Block& block)
    {
        block.phiFirst = uint32_t(impl.phis.size());
        for (size_t at : raw.instructions) {
            if (spv::Op(w[at] & 0xFFFF) != spv::OpPhi) continue;
            const uint32_t count = w[at] >> 16;
            Phi phi{.dst = Reg(w[at + 2]), .scalars = Scalars(w[at + 1]), .extra = uint32_t(impl.extra.size())};
            for (uint32_t k = 3; k + 1 < count; k += 2) {
                impl.extra.push_back(Reg(w[at + k]));
                impl.extra.push_back(BlockIndex(w[at + k + 1]));
                ++phi.count;
            }
            impl.maxPhiScalars += phi.scalars;
            impl.phis.push_back(phi);
        }
        block.phiEnd = uint32_t(impl.phis.size());
        block.first = uint32_t(impl.code.size());

        for (size_t at : raw.instructions) {
            const auto op = spv::Op(w[at] & 0xFFFF);
            const uint32_t* in = &w[at];
            const uint32_t count = in[0] >> 16;
            switch (op) {
            case spv::OpPhi:
            case spv::OpSelectionMerge:
            case spv::OpLoopMerge:
            case spv::OpVariable:   // static pointer, allocated above
            case spv::OpLine:
            case spv::OpNoLine:
            case spv::OpNop:
            case spv::OpLifetimeStart:
            case spv::OpLifetimeStop:
            case spv::OpUndef: break;
            case spv::OpBranch:
                block.term = Term::Branch;
                block.target = BlockIndex(in[1]);
                break;
            case spv::OpBranchConditional:
                block.term = Term::Conditional;
                block.cond = Reg(in[1]);
                block.target = BlockIndex(in[2]);
                block.other = BlockIndex(in[3]);
                break;
            case spv::OpSwitch:
                block.term = Term::Switch;
                block.cond = Reg(in[1]);
                block.target = BlockIndex(in[2]);
                block.caseFirst = uint32_t(impl.cases.size());
                for (uint32_t k = 3; k + 1 < count; k += 2) impl.cases.push_back({in[k], BlockIndex(in[k + 1])});
                block.caseCount = uint32_t(impl.cases.size()) - block.caseFirst;
                break;
            case spv::OpReturn: block.term = Term::Return; break;
            case spv::OpUnreachable: block.term = Term::Return; break;
            case spv::OpKill:
            case spv::OpTerminateInvocation:
                block.term = Term::Kill;
                prog.canDiscard = true;
                break;
            case spv::OpReturnValue: return Error("OpReturnValue in the entry point");
            default:
                if (!DecodeInstruction(op, in, count)) return false;
                break;
            }
        }
        block.end = uint32_t(impl.code.size());
        return m_error.empty();
    }

    bool DecodeInstruction(spv::Op op, const uint32_t* in, uint32_t count)
    {
        bool hasResult = false, hasType = false;
        spv::HasResultAndType(op, &hasResult, &hasType);
        Instr ins{.op = uint32_t(op)};
        uint32_t type = 0;
        if (hasResult && hasType) {
            type = in[1];
            ins.dst = Reg(in[2]);
            ins.n = Scalars(type);
        }
        auto operand = [&](uint32_t k) { return Reg(in[k]); };

        switch (op) {
        // --- memory ---
        case spv::OpAccessChain:
        case spv::OpInBoundsAccessChain: return AccessChain(in, count);
        case spv::OpLoad: {
            ins.a = operand(3);
            const Pointer& p = PointerOf(in[3]);
            ins.m = uint32_t(p.space);
            ins.b = p.buffer;
            if (p.space == Space::Uniform || p.space == Space::Storage) {
                std::vector<uint32_t> plan;
                BufferPlan(p.pointee, p.matrixStride, p.rowMajor, p.vectorStride, 0, plan);
                ins.extra = uint32_t(impl.extra.size());
                ins.count = uint32_t(plan.size());
                impl.extra.insert(impl.extra.end(), plan.begin(), plan.end());
            }
            break;
        }
        case spv::OpStore: {
            const Pointer& p = PointerOf(in[1]);
            if (p.space != Space::Memory) return Error("stores to buffers or images are not supported");
            ins.a = operand(1);
            ins.b = operand(2);
            ins.n = Scalars(p.pointee);
            break;
        }
        case spv::OpCopyMemory: {
            const Pointer& dst = PointerOf(in[1]);
            const Pointer& src = PointerOf(in[2]);
            if (dst.space != Space::Memory || src.space != Space::Memory)
                return Error("OpCopyMemory is only supported between variables");
            ins.a = operand(1);
            ins.b = operand(2);
            ins.n = Scalars(dst.pointee);
            break;
        }
        case spv::OpCopyObject:
        case spv::OpCopyLogical:
            ins.op = spv::OpCopyObject;
            ins.a = operand(3);
            if (T(type).kind == Kind::Pointer) m_pointers[in[2]] = PointerOf(in[3]);
            break;

        // --- composites ---
        case spv::OpCompositeConstruct: {
            ins.extra = uint32_t(impl.extra.size());
            for (uint32_t k = 3; k < count; ++k) {
                impl.extra.push_back(operand(k));
                impl.extra.push_back(Scalars(m_typeOf[in[k]]));
                ++ins.count;
            }
            break;
        }
        case spv::OpCompositeExtract:
        case spv::OpCompositeInsert: {
            const bool insert = op == spv::OpCompositeInsert;
            const uint32_t composite = insert ? in[4] : in[3];
            uint32_t t = m_typeOf[composite], offset = 0;
            for (uint32_t k = insert ? 5 : 4; k < count; ++k) {
                const Type& ct = T(t);
                if (ct.kind == Kind::Struct) {
                    offset += ct.memberScalar[in[k]];
                    t = ct.members[in[k]];
                } else {
                    offset += in[k] * Scalars(ct.element);
                    t = ct.element;
                }
            }
            ins.a = Reg(composite);
            ins.m = offset;
            if (insert) {
                ins.b = operand(3);
                ins.c = Scalars(t);
            }
            break;
        }
        case spv::OpVectorShuffle: {
            ins.a = operand(3);
            ins.b = operand(4);
            ins.m = Scalars(m_typeOf[in[3]]);
            ins.extra = uint32_t(impl.extra.size());
            for (uint32_t k = 5; k < count; ++k) impl.extra.push_back(in[k]);
            break;
        }
        case spv::OpVectorExtractDynamic:
            ins.a = operand(3);
            ins.b = operand(4);
            ins.m = Scalars(m_typeOf[in[3]]);
            break;
        case spv::OpVectorInsertDynamic:
            ins.a = operand(3);
            ins.b = operand(4);
            ins.c = operand(5);
            break;
        case spv::OpTranspose:
            ins.a = operand(3);
            ins.m = T(T(type).element).count;   // result rows = source columns
            break;
        case spv::OpSelect:
            ins.a = operand(3);
            ins.b = operand(4);
            ins.c = operand(5);
            ins.m = Scalars(m_typeOf[in[3]]);   // 1: scalar condition for a composite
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
        case spv::OpFwidthCoarse: ins.a = operand(3); break;
        case spv::OpAny:
        case spv::OpAll:
            ins.a = operand(3);
            ins.m = Scalars(m_typeOf[in[3]]);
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
            ins.a = operand(3);
            ins.b = operand(4);
            break;

        // --- linear algebra ---
        case spv::OpVectorTimesScalar:
        case spv::OpMatrixTimesScalar:
            ins.a = operand(3);
            ins.b = operand(4);
            break;
        case spv::OpDot:
            ins.a = operand(3);
            ins.b = operand(4);
            ins.m = Scalars(m_typeOf[in[3]]);
            break;
        case spv::OpMatrixTimesVector: {   // (rows x cols) * cols -> rows
            const Type& mt = T(m_typeOf[in[3]]);
            ins.a = operand(3);
            ins.b = operand(4);
            ins.m = mt.count;   // columns
            break;
        }
        case spv::OpVectorTimesMatrix: {   // rows * (rows x cols) -> cols
            const Type& mt = T(m_typeOf[in[4]]);
            ins.a = operand(3);
            ins.b = operand(4);
            ins.m = T(mt.element).count;   // rows
            break;
        }
        case spv::OpMatrixTimesMatrix: {   // (R x K) * (K x C)
            const Type& lt = T(m_typeOf[in[3]]);
            ins.a = operand(3);
            ins.b = operand(4);
            ins.m = lt.count;                  // K
            ins.c = T(lt.element).count;       // R
            break;
        }
        case spv::OpOuterProduct:
            ins.a = operand(3);
            ins.b = operand(4);
            ins.m = Scalars(m_typeOf[in[3]]);   // rows
            break;

        // --- images ---
        case spv::OpSampledImage: return Error("separate samplers are not supported (use sampler2D)");
        case spv::OpImage: ins.op = spv::OpCopyObject; ins.a = operand(3); break;
        case spv::OpImageSampleImplicitLod:
        case spv::OpImageSampleExplicitLod:
        case spv::OpImageSampleDrefImplicitLod:
        case spv::OpImageSampleDrefExplicitLod:
        case spv::OpImageSampleProjImplicitLod:
        case spv::OpImageSampleProjExplicitLod:
        case spv::OpImageSampleProjDrefImplicitLod:
        case spv::OpImageSampleProjDrefExplicitLod: return ImageSample(op, in, count, ins);
        case spv::OpImageFetch:
            ins.a = operand(3);
            ins.b = operand(4);
            ins.c = kNone;
            if (count > 5 && (in[5] & spv::ImageOperandsLodMask)) ins.c = operand(6);
            ins.m = T(m_typeOf[in[3]]).arrayed ? kSampleArrayed : 0;
            break;
        case spv::OpImageQuerySizeLod:
        case spv::OpImageQuerySize:
            ins.a = operand(3);
            ins.b = op == spv::OpImageQuerySizeLod ? operand(4) : kNone;
            break;
        case spv::OpImageQueryLevels: ins.a = operand(3); break;

        // --- fragment ---
        case spv::OpDemoteToHelperInvocation:
            prog.canDiscard = true;
            break;
        case spv::OpIsHelperInvocationEXT: break;

        case spv::OpExtInst: return ExtInst(in, count, ins);

        default: return Error(std::format("unsupported instruction {}", spv::OpToString(op)));
        }
        impl.code.push_back(ins);
        return m_error.empty();
    }

    const Pointer& PointerOf(uint32_t id)
    {
        auto it = m_pointers.find(id);
        if (it == m_pointers.end()) {
            Error(std::format("unknown pointer %{}", id));
            static Pointer none;
            return none;
        }
        return it->second;
    }

    // Pointer arithmetic: static part folded, dynamic indices kept as (register, stride, signed).
    bool AccessChain(const uint32_t* in, uint32_t count)
    {
        const uint32_t type = in[1], id = in[2];
        Pointer p = PointerOf(in[3]);
        const bool memory = p.space == Space::Memory || p.space == Space::Binding;
        uint32_t current = p.pointee, staticOffset = 0;
        Instr ins{.op = spv::OpAccessChain, .dst = Reg(id), .a = Reg(in[3]), .extra = uint32_t(impl.extra.size())};
        for (uint32_t k = 4; k < count; ++k) {
            const Type& t = T(current);
            const uint32_t index = in[k];
            uint32_t stride = 0, next = 0;
            switch (t.kind) {
            case Kind::Struct: {
                const uint32_t m = ConstantU32(index);
                next = t.members[m];
                if (memory) {
                    staticOffset += t.memberScalar[m];
                } else {
                    const Deco& d = m_deco[current];
                    MemberDeco md = m < d.members.size() ? d.members[m] : MemberDeco{};
                    staticOffset += md.offset;
                    p.matrixStride = md.matrixStride;
                    p.rowMajor = md.rowMajor;
                }
                current = next;
                continue;
            }
            case Kind::Array:
            case Kind::RuntimeArray:
                next = t.element;
                stride = memory ? Scalars(next) : m_deco[current].arrayStride;
                break;
            case Kind::Matrix:
                next = t.element;
                stride = memory ? Scalars(next) : (p.rowMajor ? 4 : p.matrixStride);
                if (!memory) p.vectorStride = p.rowMajor ? p.matrixStride : 4;
                break;
            case Kind::Vector:
                next = t.element;
                stride = memory ? 1 : p.vectorStride;
                break;
            default: return Error("bad access chain");
            }
            auto constant = m_constants.find(index);
            if (constant != m_constants.end()) {
                staticOffset += constant->second * stride;
            } else {
                impl.extra.push_back(Reg(index));
                impl.extra.push_back(stride);
                ++ins.count;
            }
            current = next;
        }
        if (T(type).kind != Kind::Pointer) return Error("access chain without a pointer type");
        p.pointee = current;
        if (T(current).kind != Kind::Matrix && T(current).kind != Kind::Vector) p.vectorStride = 4;
        ins.m = staticOffset;
        m_pointers[id] = p;
        impl.code.push_back(ins);
        return m_error.empty();
    }

    bool ImageSample(spv::Op op, const uint32_t* in, uint32_t count, Instr& ins)
    {
        const bool dref = op == spv::OpImageSampleDrefImplicitLod || op == spv::OpImageSampleDrefExplicitLod ||
                          op == spv::OpImageSampleProjDrefImplicitLod || op == spv::OpImageSampleProjDrefExplicitLod;
        const bool proj = op == spv::OpImageSampleProjImplicitLod || op == spv::OpImageSampleProjExplicitLod ||
                          op == spv::OpImageSampleProjDrefImplicitLod || op == spv::OpImageSampleProjDrefExplicitLod;
        const Type& image = T(m_typeOf[in[3]]);
        ins.op = spv::OpImageSampleImplicitLod;   // one implementation, flags below
        ins.a = Reg(in[3]);
        ins.b = Reg(in[4]);
        ins.c = kNone;
        ins.m = (dref ? kSampleDref : 0) | (proj ? kSampleProj : 0) | (image.arrayed ? kSampleArrayed : 0);
        uint32_t k = 5;
        if (dref) ins.c = Reg(in[k++]);
        // Image operands: lod / bias / grad registers in extra.
        uint32_t lod = kNone, bias = kNone, gradX = kNone, gradY = kNone;
        if (k < count) {
            const uint32_t mask = in[k++];
            if (mask & spv::ImageOperandsBiasMask) bias = Reg(in[k++]);
            if (mask & spv::ImageOperandsLodMask) lod = Reg(in[k++]);
            if (mask & spv::ImageOperandsGradMask) {
                gradX = Reg(in[k++]);
                gradY = Reg(in[k++]);
            }
            if (mask & ~uint32_t(spv::ImageOperandsBiasMask | spv::ImageOperandsLodMask | spv::ImageOperandsGradMask))
                return Error("texture offsets and other image operands are not supported");
        }
        if (lod != kNone) ins.m |= kSampleExplicitLod;
        if (gradX != kNone) ins.m |= kSampleGrad;
        if (bias != kNone) ins.m |= kSampleBias;
        ins.extra = PushExtra({lod, bias, gradX, gradY});
        impl.code.push_back(ins);
        return m_error.empty();
    }

    bool ExtInst(const uint32_t* in, uint32_t count, Instr& ins)
    {
        if (in[3] != m_glslSet) return Error("unsupported extended instruction set");
        const uint32_t glsl = in[4];
        ins.op = kExtBase + glsl;
        ins.a = count > 5 ? Reg(in[5]) : 0;
        ins.b = count > 6 ? Reg(in[6]) : 0;
        ins.c = count > 7 ? Reg(in[7]) : 0;
        ins.m = count > 5 ? Scalars(m_typeOf[in[5]]) : 0;   // first operand size (Length, Distance, ...)
        switch (glsl) {
        case GLSLstd450Round: case GLSLstd450RoundEven: case GLSLstd450Trunc: case GLSLstd450FAbs:
        case GLSLstd450SAbs: case GLSLstd450FSign: case GLSLstd450SSign: case GLSLstd450Floor:
        case GLSLstd450Ceil: case GLSLstd450Fract: case GLSLstd450Radians: case GLSLstd450Degrees:
        case GLSLstd450Sin: case GLSLstd450Cos: case GLSLstd450Tan: case GLSLstd450Asin: case GLSLstd450Acos:
        case GLSLstd450Atan: case GLSLstd450Sinh: case GLSLstd450Cosh: case GLSLstd450Tanh:
        case GLSLstd450Asinh: case GLSLstd450Acosh: case GLSLstd450Atanh: case GLSLstd450Atan2:
        case GLSLstd450Pow: case GLSLstd450Exp: case GLSLstd450Log: case GLSLstd450Exp2: case GLSLstd450Log2:
        case GLSLstd450Sqrt: case GLSLstd450InverseSqrt: case GLSLstd450FMin: case GLSLstd450UMin:
        case GLSLstd450SMin: case GLSLstd450FMax: case GLSLstd450UMax: case GLSLstd450SMax:
        case GLSLstd450FClamp: case GLSLstd450UClamp: case GLSLstd450SClamp: case GLSLstd450FMix:
        case GLSLstd450Step: case GLSLstd450SmoothStep: case GLSLstd450Fma: case GLSLstd450Ldexp:
        case GLSLstd450NMin: case GLSLstd450NMax: case GLSLstd450NClamp:
        case GLSLstd450Length: case GLSLstd450Distance: case GLSLstd450Cross: case GLSLstd450Normalize:
        case GLSLstd450FaceForward: case GLSLstd450Reflect: case GLSLstd450Refract:
        case GLSLstd450Determinant: case GLSLstd450MatrixInverse:
        case GLSLstd450PackHalf2x16: case GLSLstd450UnpackHalf2x16:
        case GLSLstd450PackUnorm4x8: case GLSLstd450UnpackUnorm4x8: break;
        default: return Error(std::format("unsupported GLSL.std.450 instruction {}", glsl));
        }
        impl.code.push_back(ins);
        return m_error.empty();
    }

    const std::vector<uint32_t>& w;
    Program& prog;
    Program::Impl& impl;
    std::string m_error;
    uint32_t m_entry = 0, m_glslSet = kNone;
    std::unordered_map<uint32_t, Type> m_types;
    std::unordered_map<uint32_t, Deco> m_deco;
    std::unordered_map<uint32_t, uint32_t> m_reg, m_typeOf, m_constants;
    std::unordered_map<uint32_t, Pointer> m_pointers;
    std::unordered_map<uint32_t, uint16_t> m_blockIndex;
};

// ------------------------------------------------------------------------------------------------
// Execution helpers
// ------------------------------------------------------------------------------------------------
inline Word F(float f) { return Word{.f = f}; }
inline Word I(int32_t i) { return Word{.i = i}; }
inline Word U(uint32_t u) { return Word{.u = u}; }
inline Word B(bool b) { return Word{.u = b ? 1u : 0u}; }

int32_t FloatToInt(float f)
{
    if (!(f == f)) return 0;
    if (f >= 2147483647.0f) return std::numeric_limits<int32_t>::max();
    if (f <= -2147483648.0f) return std::numeric_limits<int32_t>::min();
    return int32_t(f);
}

uint32_t FloatToUint(float f)
{
    if (!(f > 0.0f)) return 0;
    if (f >= 4294967295.0f) return std::numeric_limits<uint32_t>::max();
    return uint32_t(f);
}

float Sign(float x) { return x > 0.0f ? 1.0f : x < 0.0f ? -1.0f : 0.0f; }

} // namespace

std::shared_ptr<Program> Program::Load(const std::vector<uint32_t>& spirv, std::string& error)
{
    auto program = std::make_shared<Program>();
    program->impl = std::make_shared<Impl>();
    Loader loader(spirv, *program);
    if (!loader.Load(error)) return nullptr;
    return program;
}

Invocation::Invocation(std::shared_ptr<const Program> program) : m_program(std::move(program))
{
    m_regs = m_program->impl->regTemplate;
    m_memory.assign(size_t(m_program->impl->memoryScalars) * kLanes, Word{.u = 0});
    m_phiTemp.resize(size_t(m_program->impl->maxPhiScalars) * kLanes);
}

Invocation::~Invocation() = default;

uint32_t Invocation::Run(const Resources& res, uint32_t laneMask)
{
    const Program::Impl& p = *m_program->impl;
    Word* R = m_regs.data();
    Word* M = m_memory.data();
    const uint32_t memoryScalars = p.memoryScalars;
    const bool fragment = m_program->stage == Program::Stage::Fragment;

    for (const auto& [mem, reg, scalars] : p.initializers)
        for (uint32_t s = 0; s < scalars; ++s)
            for (int l = 0; l < kLanes; ++l) M[(mem + s) * kLanes + l] = R[reg + s * kLanes + l];

    uint16_t block[kLanes], previous[kLanes] = {kDone, kDone, kDone, kDone};
    for (int l = 0; l < kLanes; ++l) block[l] = (laneMask >> l) & 1 ? 0 : kDone;
    uint32_t discarded = 0;
    Word* phiTemp = m_phiTemp.data();

#define LANES for (int l = 0; l < kLanes; ++l) if (mask & (1u << l))
#define V(reg, s) R[(reg) + (s) * kLanes + l]

    for (;;) {
        uint16_t b = kDone;
        for (int l = 0; l < kLanes; ++l) b = std::min(b, block[l]);
        if (b == kDone) break;
        uint32_t mask = 0;
        for (int l = 0; l < kLanes; ++l)
            if (block[l] == b) mask |= 1u << l;
        const Block& blk = p.blocks[b];

        // Phis: read all, then write (they may read each other's previous values).
        if (blk.phiFirst != blk.phiEnd) {
            uint32_t t = 0;
            for (uint32_t i = blk.phiFirst; i < blk.phiEnd; ++i) {
                const Phi& phi = p.phis[i];
                LANES {
                    for (uint32_t k = 0; k < phi.count; ++k) {
                        if (p.extra[phi.extra + 2 * k + 1] != previous[l]) continue;
                        const uint32_t src = p.extra[phi.extra + 2 * k];
                        for (uint32_t s = 0; s < phi.scalars; ++s) phiTemp[(t + s) * kLanes + l] = V(src, s);
                        break;
                    }
                }
                t += phi.scalars;
            }
            t = 0;
            for (uint32_t i = blk.phiFirst; i < blk.phiEnd; ++i) {
                const Phi& phi = p.phis[i];
                LANES for (uint32_t s = 0; s < phi.scalars; ++s) V(phi.dst, s) = phiTemp[(t + s) * kLanes + l];
                t += phi.scalars;
            }
        }

        for (uint32_t ip = blk.first; ip < blk.end; ++ip) {
            const Instr& in = p.code[ip];
            const uint32_t d = in.dst, a = in.a, bb = in.b, c = in.c, n = in.n;
            switch (in.op) {
            // --- memory ---
            case spv::OpAccessChain:
                LANES {
                    uint32_t offset = R[a + l].u + in.m;
                    for (uint32_t k = 0; k < in.count; ++k)
                        offset += uint32_t(R[p.extra[in.extra + 2 * k] + l].i) * p.extra[in.extra + 2 * k + 1];
                    R[d + l].u = offset;
                }
                break;
            case spv::OpLoad:
                switch (Space(in.m)) {
                case Space::Memory:
                    LANES {
                        const uint32_t ptr = R[a + l].u;
                        for (uint32_t s = 0; s < n; ++s) V(d, s) = ptr + s < memoryScalars ? M[(ptr + s) * kLanes + l] : U(0);
                    }
                    break;
                case Space::Uniform:
                case Space::Storage: {
                    const Resources::Buffer& buf =
                        Space(in.m) == Space::Uniform ? res.uniforms[in.b] : res.storage[in.b];
                    LANES {
                        const uint32_t base = R[a + l].u;
                        for (uint32_t s = 0; s < in.count; ++s) {
                            const size_t at = size_t(base) + p.extra[in.extra + s];
                            Word v{.u = 0};
                            if (buf.data && at + 4 <= buf.size) std::memcpy(&v, buf.data + at, 4);
                            V(d, s) = v;
                        }
                    }
                    break;
                }
                case Space::Binding: LANES R[d + l].u = in.b + R[a + l].u; break;
                }
                break;
            case spv::OpStore:
                LANES {
                    const uint32_t ptr = R[a + l].u;
                    for (uint32_t s = 0; s < n; ++s)
                        if (ptr + s < memoryScalars) M[(ptr + s) * kLanes + l] = V(bb, s);
                }
                break;
            case spv::OpCopyMemory:
                LANES {
                    const uint32_t dst = R[a + l].u, src = R[bb + l].u;
                    for (uint32_t s = 0; s < n; ++s)
                        if (dst + s < memoryScalars && src + s < memoryScalars)
                            M[(dst + s) * kLanes + l] = M[(src + s) * kLanes + l];
                }
                break;
            case spv::OpCopyObject: LANES for (uint32_t s = 0; s < std::max(n, 1u); ++s) V(d, s) = V(a, s); break;

            // --- composites ---
            case spv::OpCompositeConstruct: {
                uint32_t s0 = 0;
                for (uint32_t k = 0; k < in.count; ++k) {
                    const uint32_t src = p.extra[in.extra + 2 * k], size = p.extra[in.extra + 2 * k + 1];
                    LANES for (uint32_t s = 0; s < size; ++s) V(d, s0 + s) = V(src, s);
                    s0 += size;
                }
                break;
            }
            case spv::OpCompositeExtract: LANES for (uint32_t s = 0; s < n; ++s) V(d, s) = V(a, in.m + s); break;
            case spv::OpCompositeInsert:
                LANES {
                    for (uint32_t s = 0; s < n; ++s) V(d, s) = V(a, s);
                    for (uint32_t s = 0; s < c; ++s) V(d, in.m + s) = V(bb, s);
                }
                break;
            case spv::OpVectorShuffle:
                LANES for (uint32_t s = 0; s < n; ++s) {
                    const uint32_t k = p.extra[in.extra + s];
                    V(d, s) = k == kNone ? U(0) : k < in.m ? V(a, k) : V(bb, k - in.m);
                }
                break;
            case spv::OpVectorExtractDynamic:
                LANES {
                    const uint32_t k = R[bb + l].u;
                    V(d, 0) = k < in.m ? V(a, k) : U(0);
                }
                break;
            case spv::OpVectorInsertDynamic:
                LANES {
                    const uint32_t k = R[c + l].u;
                    for (uint32_t s = 0; s < n; ++s) V(d, s) = V(a, s);
                    if (k < n) V(d, k) = V(bb, 0);
                }
                break;
            case spv::OpTranspose: {   // result: rows = in.m (source columns), columns = n / rows
                const uint32_t rows = in.m, cols = n / rows;
                LANES for (uint32_t col = 0; col < cols; ++col) for (uint32_t r = 0; r < rows; ++r)
                    V(d, col * rows + r) = V(a, r * cols + col);
                break;
            }
            case spv::OpSelect:
                LANES for (uint32_t s = 0; s < n; ++s) V(d, s) = V(a, in.m == 1 ? 0 : s).u ? V(bb, s) : V(c, s);
                break;

            // --- one operand ---
#define UNARY(OP, EXPR) \
    case spv::OP: LANES for (uint32_t s = 0; s < n; ++s) { const Word x = V(a, s); V(d, s) = EXPR; } break;
                UNARY(OpFNegate, F(-x.f))
                UNARY(OpSNegate, U(0u - x.u))
                UNARY(OpNot, U(~x.u))
                UNARY(OpLogicalNot, B(!x.u))
                UNARY(OpConvertFToS, I(FloatToInt(x.f)))
                UNARY(OpConvertFToU, U(FloatToUint(x.f)))
                UNARY(OpConvertSToF, F(float(x.i)))
                UNARY(OpConvertUToF, F(float(x.u)))
                UNARY(OpBitcast, x)
                UNARY(OpUConvert, x)
                UNARY(OpSConvert, x)
                UNARY(OpFConvert, x)
                UNARY(OpQuantizeToF16, F(glm::unpackHalf1x16(glm::packHalf1x16(x.f))))
                UNARY(OpIsNan, B(std::isnan(x.f)))
                UNARY(OpIsInf, B(std::isinf(x.f)))
#undef UNARY
            case spv::OpAny: LANES { bool r = false; for (uint32_t s = 0; s < in.m; ++s) r |= V(a, s).u != 0; V(d, 0) = B(r); } break;
            case spv::OpAll: LANES { bool r = true; for (uint32_t s = 0; s < in.m; ++s) r &= V(a, s).u != 0; V(d, 0) = B(r); } break;

            // Derivatives: lanes are (x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1).
            case spv::OpDPdx:
            case spv::OpDPdxFine:
            case spv::OpDPdxCoarse:
            case spv::OpDPdy:
            case spv::OpDPdyFine:
            case spv::OpDPdyCoarse:
            case spv::OpFwidth:
            case spv::OpFwidthFine:
            case spv::OpFwidthCoarse: {
                const bool dx = in.op == spv::OpDPdx || in.op == spv::OpDPdxFine || in.op == spv::OpDPdxCoarse;
                const bool width = in.op == spv::OpFwidth || in.op == spv::OpFwidthFine || in.op == spv::OpFwidthCoarse;
                for (uint32_t s = 0; s < n; ++s) {
                    float v[kLanes];
                    for (int l = 0; l < kLanes; ++l) v[l] = V(a, s).f;
                    LANES {
                        const float ddx = v[(l & 2) | 1] - v[l & 2], ddy = v[2 | (l & 1)] - v[l & 1];
                        V(d, s) = F(!fragment ? 0.0f : width ? std::abs(ddx) + std::abs(ddy) : dx ? ddx : ddy);
                    }
                }
                break;
            }

            // --- two operands ---
#define BINARY(OP, EXPR) \
    case spv::OP: LANES for (uint32_t s = 0; s < n; ++s) { const Word x = V(a, s), y = V(bb, s); V(d, s) = EXPR; } break;
                BINARY(OpFAdd, F(x.f + y.f))
                BINARY(OpFSub, F(x.f - y.f))
                BINARY(OpFMul, F(x.f * y.f))
                BINARY(OpFDiv, F(x.f / y.f))
                BINARY(OpFMod, F(x.f - y.f * std::floor(x.f / y.f)))
                BINARY(OpFRem, F(std::fmod(x.f, y.f)))
                BINARY(OpIAdd, U(x.u + y.u))
                BINARY(OpISub, U(x.u - y.u))
                BINARY(OpIMul, U(x.u * y.u))
                BINARY(OpSDiv, I(y.i == 0 || (y.i == -1 && x.i == std::numeric_limits<int32_t>::min()) ? 0 : x.i / y.i))
                BINARY(OpUDiv, U(y.u == 0 ? 0 : x.u / y.u))
                BINARY(OpSRem, I(y.i == 0 || y.i == -1 ? 0 : x.i % y.i))
                BINARY(OpSMod, I(y.i == 0 || y.i == -1 ? 0 : ((x.i % y.i) + y.i) % y.i))
                BINARY(OpUMod, U(y.u == 0 ? 0 : x.u % y.u))
                BINARY(OpShiftLeftLogical, U(x.u << (y.u & 31)))
                BINARY(OpShiftRightLogical, U(x.u >> (y.u & 31)))
                BINARY(OpShiftRightArithmetic, I(x.i >> (y.u & 31)))
                BINARY(OpBitwiseAnd, U(x.u & y.u))
                BINARY(OpBitwiseOr, U(x.u | y.u))
                BINARY(OpBitwiseXor, U(x.u ^ y.u))
                BINARY(OpLogicalAnd, B(x.u && y.u))
                BINARY(OpLogicalOr, B(x.u || y.u))
                BINARY(OpLogicalEqual, B((x.u != 0) == (y.u != 0)))
                BINARY(OpLogicalNotEqual, B((x.u != 0) != (y.u != 0)))
                BINARY(OpIEqual, B(x.u == y.u))
                BINARY(OpINotEqual, B(x.u != y.u))
                BINARY(OpSLessThan, B(x.i < y.i))
                BINARY(OpSLessThanEqual, B(x.i <= y.i))
                BINARY(OpSGreaterThan, B(x.i > y.i))
                BINARY(OpSGreaterThanEqual, B(x.i >= y.i))
                BINARY(OpULessThan, B(x.u < y.u))
                BINARY(OpULessThanEqual, B(x.u <= y.u))
                BINARY(OpUGreaterThan, B(x.u > y.u))
                BINARY(OpUGreaterThanEqual, B(x.u >= y.u))
                BINARY(OpFOrdEqual, B(x.f == y.f))
                BINARY(OpFOrdNotEqual, B(x.f != y.f && !std::isnan(x.f) && !std::isnan(y.f)))
                BINARY(OpFOrdLessThan, B(x.f < y.f))
                BINARY(OpFOrdLessThanEqual, B(x.f <= y.f))
                BINARY(OpFOrdGreaterThan, B(x.f > y.f))
                BINARY(OpFOrdGreaterThanEqual, B(x.f >= y.f))
                BINARY(OpFUnordEqual, B(!(x.f != y.f)))
                BINARY(OpFUnordNotEqual, B(x.f != y.f))
                BINARY(OpFUnordLessThan, B(!(x.f >= y.f)))
                BINARY(OpFUnordLessThanEqual, B(!(x.f > y.f)))
                BINARY(OpFUnordGreaterThan, B(!(x.f <= y.f)))
                BINARY(OpFUnordGreaterThanEqual, B(!(x.f < y.f)))
#undef BINARY

            // --- linear algebra (column-major) ---
            case spv::OpVectorTimesScalar:
            case spv::OpMatrixTimesScalar:
                LANES { const float k = V(bb, 0).f; for (uint32_t s = 0; s < n; ++s) V(d, s) = F(V(a, s).f * k); }
                break;
            case spv::OpDot:
                LANES {
                    float sum = 0.0f;
                    for (uint32_t s = 0; s < in.m; ++s) sum += V(a, s).f * V(bb, s).f;
                    V(d, 0) = F(sum);
                }
                break;
            case spv::OpMatrixTimesVector: {   // n rows, in.m columns
                LANES {
                    float r[4] = {};
                    for (uint32_t col = 0; col < in.m; ++col) {
                        const float v = V(bb, col).f;
                        for (uint32_t row = 0; row < n && row < 4; ++row) r[row] += V(a, col * n + row).f * v;
                    }
                    for (uint32_t row = 0; row < n && row < 4; ++row) V(d, row) = F(r[row]);
                }
                break;
            }
            case spv::OpVectorTimesMatrix:   // in.m rows, n columns
                LANES for (uint32_t col = 0; col < n; ++col) {
                    float sum = 0.0f;
                    for (uint32_t row = 0; row < in.m; ++row) sum += V(a, row).f * V(bb, col * in.m + row).f;
                    V(d, col) = F(sum);
                }
                break;
            case spv::OpMatrixTimesMatrix: {   // (c rows x in.m) * (in.m x cols)
                const uint32_t rows = c, inner = in.m, cols = n / rows;
                LANES {
                    float r[16];
                    for (uint32_t col = 0; col < cols; ++col)
                        for (uint32_t row = 0; row < rows; ++row) {
                            float sum = 0.0f;
                            for (uint32_t k = 0; k < inner; ++k) sum += V(a, k * rows + row).f * V(bb, col * inner + k).f;
                            r[col * rows + row] = sum;
                        }
                    for (uint32_t s = 0; s < n && s < 16; ++s) V(d, s) = F(r[s]);
                }
                break;
            }
            case spv::OpOuterProduct: {   // in.m rows
                const uint32_t rows = in.m, cols = n / rows;
                LANES for (uint32_t col = 0; col < cols; ++col) for (uint32_t row = 0; row < rows; ++row)
                    V(d, col * rows + row) = F(V(a, row).f * V(bb, col).f);
                break;
            }

            // --- images ---
            case spv::OpImageSampleImplicitLod: {
                const uint32_t lodReg = p.extra[in.extra], biasReg = p.extra[in.extra + 1];
                const uint32_t gradX = p.extra[in.extra + 2], gradY = p.extra[in.extra + 3];
                const bool dref = in.m & kSampleDref, proj = in.m & kSampleProj, arrayed = in.m & kSampleArrayed;
                // Coordinates of all lanes (derivatives need the whole quad).
                glm::vec2 uv[kLanes];
                float layer[kLanes], ref[kLanes];
                for (int l = 0; l < kLanes; ++l) {
                    uv[l] = {R[bb + l].f, R[bb + kLanes + l].f};
                    layer[l] = arrayed ? R[bb + 2 * kLanes + l].f : 0.0f;
                    ref[l] = dref ? R[c + l].f : 0.0f;
                    if (proj) {   // last coordinate divides
                        const float q = R[bb + (arrayed ? 3 : 2) * kLanes + l].f;
                        uv[l] /= q;
                        ref[l] /= q;
                    }
                }
                LANES {
                    const uint32_t slot = R[a + l].u;
                    const SwTexture* tex = slot < kMaxBindings ? res.textures[slot] : nullptr;
                    const SwSampler* smp = slot < kMaxBindings ? res.samplers[slot] : nullptr;
                    glm::vec4 result(0.0f, 0.0f, 0.0f, 1.0f);
                    if (tex && smp) {
                        glm::vec2 ddx(0.0f), ddy(0.0f);
                        if (in.m & kSampleGrad) {
                            ddx = {R[gradX + l].f, R[gradX + kLanes + l].f};
                            ddy = {R[gradY + l].f, R[gradY + kLanes + l].f};
                        } else if (fragment) {
                            ddx = uv[(l & 2) | 1] - uv[l & 2];
                            ddy = uv[2 | (l & 1)] - uv[l & 1];
                        }
                        const bool explicitLod = in.m & kSampleExplicitLod;
                        const float lod = explicitLod ? R[lodReg + l].f : 0.0f;
                        const int layerIndex = int(std::floor(layer[l] + 0.5f));
                        if (dref) {
                            result.x = SampleCompare(*tex, *smp, uv[l], layerIndex, ref[l], ddx, ddy,
                                                     explicitLod || !fragment, lod);
                        } else if (explicitLod || (!fragment && !(in.m & kSampleGrad))) {
                            result = SampleLod(*tex, *smp, uv[l], layerIndex, lod);
                        } else {
                            const float bias = (in.m & kSampleBias) ? R[biasReg + l].f : 0.0f;
                            result = SampleGrad(*tex, *smp, uv[l], layerIndex, ddx, ddy, bias);
                        }
                    }
                    for (uint32_t s = 0; s < n; ++s) V(d, s) = F(result[int(s)]);
                }
                break;
            }
            case spv::OpImageFetch:
                LANES {
                    const uint32_t slot = R[a + l].u;
                    const SwTexture* tex = slot < kMaxBindings ? res.textures[slot] : nullptr;
                    glm::vec4 result(0.0f, 0.0f, 0.0f, 1.0f);
                    if (tex) {
                        const int mip = c == kNone ? 0 : R[c + l].i;
                        const int x = R[bb + l].i, y = R[bb + kLanes + l].i;
                        const int layer = (in.m & kSampleArrayed) ? R[bb + 2 * kLanes + l].i : 0;
                        if (mip >= 0 && mip < tex->mips && x >= 0 && y >= 0 && x < tex->Width(mip) &&
                            y < tex->Height(mip) && layer >= 0 && layer < tex->layers)
                            result = tex->Fetch(mip, layer, x, y);
                    }
                    for (uint32_t s = 0; s < n; ++s) V(d, s) = F(result[int(s)]);
                }
                break;
            case spv::OpImageQuerySizeLod:
            case spv::OpImageQuerySize:
                LANES {
                    const uint32_t slot = R[a + l].u;
                    const SwTexture* tex = slot < kMaxBindings ? res.textures[slot] : nullptr;
                    const int mip = bb == kNone ? 0 : R[bb + l].i;
                    const int32_t size[3] = {tex ? tex->Width(mip) : 0, tex ? tex->Height(mip) : 0, tex ? tex->layers : 0};
                    for (uint32_t s = 0; s < n && s < 3; ++s) V(d, s) = I(size[s]);
                }
                break;
            case spv::OpImageQueryLevels:
                LANES {
                    const uint32_t slot = R[a + l].u;
                    const SwTexture* tex = slot < kMaxBindings ? res.textures[slot] : nullptr;
                    V(d, 0) = I(tex ? tex->mips : 0);
                }
                break;

            // --- fragment ---
            case spv::OpDemoteToHelperInvocation: discarded |= mask; break;
            case spv::OpIsHelperInvocationEXT: LANES V(d, 0) = B((discarded >> l) & 1); break;

            default: {
                if (in.op < kExtBase) break;
                // --- GLSL.std.450 ---
#define EXT1(OP, EXPR) \
    case GLSLstd450##OP: LANES for (uint32_t s = 0; s < n; ++s) { const Word x = V(a, s); V(d, s) = EXPR; } break;
#define EXT2(OP, EXPR) \
    case GLSLstd450##OP: LANES for (uint32_t s = 0; s < n; ++s) { const Word x = V(a, s), y = V(bb, s); V(d, s) = EXPR; } break;
#define EXT3(OP, EXPR) \
    case GLSLstd450##OP: LANES for (uint32_t s = 0; s < n; ++s) { const Word x = V(a, s), y = V(bb, s), z = V(c, s); V(d, s) = EXPR; } break;
                switch (in.op - kExtBase) {
                    EXT1(Round, F(std::round(x.f)))
                    EXT1(RoundEven, F(std::nearbyint(x.f)))
                    EXT1(Trunc, F(std::trunc(x.f)))
                    EXT1(FAbs, F(std::abs(x.f)))
                    EXT1(SAbs, I(x.i < 0 ? int32_t(0u - x.u) : x.i))
                    EXT1(FSign, F(Sign(x.f)))
                    EXT1(SSign, I(x.i > 0 ? 1 : x.i < 0 ? -1 : 0))
                    EXT1(Floor, F(std::floor(x.f)))
                    EXT1(Ceil, F(std::ceil(x.f)))
                    EXT1(Fract, F(x.f - std::floor(x.f)))
                    EXT1(Radians, F(glm::radians(x.f)))
                    EXT1(Degrees, F(glm::degrees(x.f)))
                    EXT1(Sin, F(std::sin(x.f)))
                    EXT1(Cos, F(std::cos(x.f)))
                    EXT1(Tan, F(std::tan(x.f)))
                    EXT1(Asin, F(std::asin(x.f)))
                    EXT1(Acos, F(std::acos(x.f)))
                    EXT1(Atan, F(std::atan(x.f)))
                    EXT1(Sinh, F(std::sinh(x.f)))
                    EXT1(Cosh, F(std::cosh(x.f)))
                    EXT1(Tanh, F(std::tanh(x.f)))
                    EXT1(Asinh, F(std::asinh(x.f)))
                    EXT1(Acosh, F(std::acosh(x.f)))
                    EXT1(Atanh, F(std::atanh(x.f)))
                    EXT2(Atan2, F(std::atan2(x.f, y.f)))
                    EXT2(Pow, F(std::pow(x.f, y.f)))
                    EXT1(Exp, F(std::exp(x.f)))
                    EXT1(Log, F(std::log(x.f)))
                    EXT1(Exp2, F(std::exp2(x.f)))
                    EXT1(Log2, F(std::log2(x.f)))
                    EXT1(Sqrt, F(std::sqrt(x.f)))
                    EXT1(InverseSqrt, F(1.0f / std::sqrt(x.f)))
                    EXT2(FMin, F(std::min(x.f, y.f)))
                    EXT2(UMin, U(std::min(x.u, y.u)))
                    EXT2(SMin, I(std::min(x.i, y.i)))
                    EXT2(FMax, F(std::max(x.f, y.f)))
                    EXT2(UMax, U(std::max(x.u, y.u)))
                    EXT2(SMax, I(std::max(x.i, y.i)))
                    EXT2(NMin, F(std::fmin(x.f, y.f)))
                    EXT2(NMax, F(std::fmax(x.f, y.f)))
                    EXT3(FClamp, F(std::min(std::max(x.f, y.f), z.f)))
                    EXT3(NClamp, F(std::fmin(std::fmax(x.f, y.f), z.f)))
                    EXT3(UClamp, U(std::min(std::max(x.u, y.u), z.u)))
                    EXT3(SClamp, I(std::min(std::max(x.i, y.i), z.i)))
                    EXT3(FMix, F(x.f * (1.0f - z.f) + y.f * z.f))
                    EXT2(Step, F(y.f < x.f ? 0.0f : 1.0f))
                    EXT3(SmoothStep, F([&] { float t = std::clamp((z.f - x.f) / (y.f - x.f), 0.0f, 1.0f); return t * t * (3.0f - 2.0f * t); }()))
                    EXT3(Fma, F(x.f * y.f + z.f))
                    EXT2(Ldexp, F(std::ldexp(x.f, y.i)))
                case GLSLstd450Length:
                    LANES {
                        float sum = 0.0f;
                        for (uint32_t s = 0; s < in.m; ++s) sum += V(a, s).f * V(a, s).f;
                        V(d, 0) = F(std::sqrt(sum));
                    }
                    break;
                case GLSLstd450Distance:
                    LANES {
                        float sum = 0.0f;
                        for (uint32_t s = 0; s < in.m; ++s) {
                            const float t = V(a, s).f - V(bb, s).f;
                            sum += t * t;
                        }
                        V(d, 0) = F(std::sqrt(sum));
                    }
                    break;
                case GLSLstd450Normalize:
                    LANES {
                        float sum = 0.0f;
                        for (uint32_t s = 0; s < n; ++s) sum += V(a, s).f * V(a, s).f;
                        const float inv = 1.0f / std::sqrt(sum);
                        for (uint32_t s = 0; s < n; ++s) V(d, s) = F(V(a, s).f * inv);
                    }
                    break;
                case GLSLstd450Cross:
                    LANES {
                        const glm::vec3 x(V(a, 0).f, V(a, 1).f, V(a, 2).f), y(V(bb, 0).f, V(bb, 1).f, V(bb, 2).f);
                        const glm::vec3 r = glm::cross(x, y);
                        for (int s = 0; s < 3; ++s) V(d, s) = F(r[s]);
                    }
                    break;
                case GLSLstd450FaceForward:   // N, I, Nref
                    LANES {
                        float dot = 0.0f;
                        for (uint32_t s = 0; s < n; ++s) dot += V(c, s).f * V(bb, s).f;
                        for (uint32_t s = 0; s < n; ++s) V(d, s) = F(dot < 0.0f ? V(a, s).f : -V(a, s).f);
                    }
                    break;
                case GLSLstd450Reflect:   // I, N
                    LANES {
                        float dot = 0.0f;
                        for (uint32_t s = 0; s < n; ++s) dot += V(bb, s).f * V(a, s).f;
                        for (uint32_t s = 0; s < n; ++s) V(d, s) = F(V(a, s).f - 2.0f * dot * V(bb, s).f);
                    }
                    break;
                case GLSLstd450Refract:   // I, N, eta
                    LANES {
                        float dot = 0.0f;
                        for (uint32_t s = 0; s < n; ++s) dot += V(bb, s).f * V(a, s).f;
                        const float eta = V(c, 0).f;
                        const float k = 1.0f - eta * eta * (1.0f - dot * dot);
                        for (uint32_t s = 0; s < n; ++s)
                            V(d, s) = F(k < 0.0f ? 0.0f : eta * V(a, s).f - (eta * dot + std::sqrt(k)) * V(bb, s).f);
                    }
                    break;
                case GLSLstd450Determinant:
                case GLSLstd450MatrixInverse: {
                    const uint32_t size = in.op - kExtBase == GLSLstd450Determinant
                                              ? uint32_t(std::lround(std::sqrt(double(in.m))))
                                              : uint32_t(std::lround(std::sqrt(double(n))));
                    LANES {
                        glm::mat4 m(1.0f);
                        for (uint32_t col = 0; col < size; ++col)
                            for (uint32_t row = 0; row < size; ++row) m[int(col)][int(row)] = V(a, col * size + row).f;
                        if (in.op - kExtBase == GLSLstd450Determinant) {
                            V(d, 0) = F(size == 2   ? glm::determinant(glm::mat2(m))
                                        : size == 3 ? glm::determinant(glm::mat3(m))
                                                    : glm::determinant(m));
                        } else {
                            glm::mat4 inv = size == 2   ? glm::mat4(glm::inverse(glm::mat2(m)))
                                            : size == 3 ? glm::mat4(glm::inverse(glm::mat3(m)))
                                                        : glm::inverse(m);
                            for (uint32_t col = 0; col < size; ++col)
                                for (uint32_t row = 0; row < size; ++row)
                                    V(d, col * size + row) = F(inv[int(col)][int(row)]);
                        }
                    }
                    break;
                }
                case GLSLstd450PackHalf2x16: LANES V(d, 0) = U(glm::packHalf2x16({V(a, 0).f, V(a, 1).f})); break;
                case GLSLstd450UnpackHalf2x16:
                    LANES { const glm::vec2 v = glm::unpackHalf2x16(V(a, 0).u); V(d, 0) = F(v.x); V(d, 1) = F(v.y); }
                    break;
                case GLSLstd450PackUnorm4x8:
                    LANES V(d, 0) = U(glm::packUnorm4x8({V(a, 0).f, V(a, 1).f, V(a, 2).f, V(a, 3).f}));
                    break;
                case GLSLstd450UnpackUnorm4x8:
                    LANES { const glm::vec4 v = glm::unpackUnorm4x8(V(a, 0).u); for (int s = 0; s < 4; ++s) V(d, s) = F(v[s]); }
                    break;
                default: break;
                }
#undef EXT1
#undef EXT2
#undef EXT3
                break;
            }
            }
        }

        // Terminator: where each lane goes next.
        LANES {
            previous[l] = b;
            switch (blk.term) {
            case Term::Branch: block[l] = blk.target; break;
            case Term::Conditional: block[l] = R[blk.cond + l].u ? blk.target : blk.other; break;
            case Term::Switch: {
                const uint32_t selector = R[blk.cond + l].u;
                block[l] = blk.target;
                for (uint32_t k = 0; k < blk.caseCount; ++k)
                    if (p.cases[blk.caseFirst + k].first == selector) {
                        block[l] = p.cases[blk.caseFirst + k].second;
                        break;
                    }
                break;
            }
            case Term::Return: block[l] = kDone; break;
            case Term::Kill:
                block[l] = kDone;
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
