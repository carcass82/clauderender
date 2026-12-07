#pragma once

// Strings, formatting, parsing, console output and exceptions.

#include "cr/Types.h"
#include "cr/base/Containers.h"

#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <exception>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace cr
{

using String = std::string;
using WString = std::wstring;
using StringView = std::string_view;
using Exception = std::exception;
using RuntimeError = std::runtime_error;

// A format string checked at compile time against the argument types.
template<class... A>
using FormatPattern = std::format_string<A...>;

template<class... A>
String FormatString(FormatPattern<A...> inPattern, A&&... inArgs)
{
	return std::format(inPattern, std::forward<A>(inArgs)...);
}
template<class T>
String ToString(T inValue)
{
	return std::to_string(inValue);
}

inline int StrCompare(const char* inA, const char* inB)
{
	return std::strcmp(inA, inB);
}
inline usize StrLength(const char* inText)
{
	return std::strlen(inText);
}
inline int ToLower(int inChar)
{
	return std::tolower(inChar);
}

// Parses the number at the start of `inText`. False, leaving `inoutValue` alone, when there is none.
template<class T>
bool ParseNumber(StringView inText, T& inoutValue)
{
	return std::from_chars(inText.data(), inText.data() + inText.size(), inoutValue).ec == std::errc();
}

// Lines of `inText` without their '\n' (a final newline does not add an empty line).
inline Array<String> SplitLines(StringView inText)
{
	Array<String> lines;
	for (usize start = 0; start < inText.size();)
	{
		const usize end = inText.find('\n', start);
		lines.emplace_back(inText.substr(start, end - start));
		start = end == StringView::npos ? inText.size() : end + 1;
	}
	return lines;
}

template<class... A>
void Print(const char* inFormat, A... inArgs)
{
	std::printf(inFormat, inArgs...);
}
// Writes "<prefix><message>\n" to stdout or stderr and flushes.
inline void WriteLine(bool inToError, const char* inPrefix, StringView inMessage)
{
	std::FILE* out = inToError ? stderr : stdout;
	std::fprintf(out, "%s%.*s\n", inPrefix, int(inMessage.size()), inMessage.data());
	std::fflush(out);
}

// Text of an operating system error code.
inline String SystemErrorMessage(int inCode)
{
	return std::system_category().message(inCode);
}

} // namespace cr
