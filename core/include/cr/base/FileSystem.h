#pragma once

// Paths and whole-file reads.

#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/String.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

namespace cr
{

// Members (parent_path, extension, string, operator/) are those of the wrapped type.
using Path = std::filesystem::path;

inline bool FileExists(const Path& inPath)
{
	return std::filesystem::exists(inPath);
}

// Entries of a directory; empty when it cannot be read.
inline Array<Path> ListDirectory(const Path& inDirectory)
{
	Array<Path> entries;
	std::error_code error;
	for (const auto& entry : std::filesystem::directory_iterator(inDirectory, error))
	{
		entries.push_back(entry.path());
	}
	return entries;
}

// The absolute, normalised form of `inPath`; `inPath` itself when it has none.
inline String AbsolutePathString(const String& inPath)
{
	std::error_code error; // absolute("") throws without it
	const Path full = std::filesystem::absolute(inPath, error);
	return error ? inPath : full.lexically_normal().string();
}

inline Path ReadSymlink(const Path& inPath)
{
	return std::filesystem::read_symlink(inPath);
}

// Reads up to `inMaxBytes` from the start of a file; returns the number of bytes read (0 if unreadable).
inline usize ReadFileHead(const Path& inPath, void* outBytes, usize inMaxBytes)
{
	std::ifstream file(inPath, std::ios::binary);
	if (!file)
	{
		return 0;
	}
	file.read(static_cast<char*>(outBytes), std::streamsize(inMaxBytes));
	return usize(file.gcount());
}

// The whole file, bytes unchanged. False when it cannot be opened.
inline bool ReadFile(const Path& inPath, String& outContents)
{
	std::ifstream file(inPath, std::ios::binary);
	if (!file)
	{
		return false;
	}
	std::stringstream stream;
	stream << file.rdbuf();
	outContents = stream.str();
	return true;
}

inline bool ReadFile(const Path& inPath, Array<u8>& outContents)
{
	std::ifstream file(inPath, std::ios::binary);
	if (!file)
	{
		return false;
	}
	outContents.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
	return true;
}

} // namespace cr
