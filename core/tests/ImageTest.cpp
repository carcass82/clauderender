// Self-test of the DDS / KTX decoder on small in-memory files.
#include "loaders/CompressedImage.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

int failures = 0;
#define CHECK(x) \
    if (!(x)) std::printf("line %d: %s\n", __LINE__, #x), ++failures

using Data = std::vector<uint8_t>;

void Put(Data& d, size_t offset, uint32_t v)
{
    if (d.size() < offset + 4) d.resize(offset + 4);
    for (int i = 0; i < 4; ++i) d[offset + i] = uint8_t(v >> (8 * i));
}
void Append(Data& d, std::initializer_list<uint8_t> bytes) { d.insert(d.end(), bytes); }

Data Dds(uint32_t width, uint32_t height, const char* fourCc, uint32_t dxgi = 0)
{
    Data d(128, 0);
    std::memcpy(d.data(), "DDS ", 4);
    Put(d, 4, 124);
    Put(d, 12, height);
    Put(d, 16, width);
    Put(d, 76, 32);
    Put(d, 80, 4);
    std::memcpy(&d[84], fourCc, 4);
    if (dxgi) {
        d.resize(148, 0);
        Put(d, 128, dxgi);
        Put(d, 132, 3);
    }
    return d;
}

// 1x2 RGB8: red above green in file order.
Data Ktx1(const char* orientation)
{
    Data d = {0xAB, 'K', 'T', 'X', ' ', '1', '1', 0xBB, '\r', '\n', 0x1A, '\n'};
    const uint32_t header[13] = {0x04030201, 0x1401, 1, 0x1907, 0x8051, 0x1907, 1, 2, 0, 0, 1, 1, 0};
    for (int i = 0; i < 13; ++i) Put(d, 12 + i * 4, header[i]);
    if (orientation) {
        std::string entry = std::string("KTXorientation") + '\0' + orientation + '\0';
        const size_t start = d.size();
        Put(d, start, uint32_t(entry.size()));
        d.insert(d.end(), entry.begin(), entry.end());
        while (d.size() % 4) d.push_back(0);
        Put(d, 60, uint32_t(d.size() - start));
    }
    Put(d, d.size(), 8);
    Append(d, {255, 0, 0, 0, 0, 255, 0, 0});   // rows padded to 4 bytes
    return d;
}

Data Ktx2(uint32_t format, uint32_t width, uint32_t height, std::initializer_list<uint8_t> payload)
{
    Data d = {0xAB, 'K', 'T', 'X', ' ', '2', '0', 0xBB, '\r', '\n', 0x1A, '\n'};
    d.resize(104, 0);
    Put(d, 12, format);
    Put(d, 20, width);
    Put(d, 24, height);
    Put(d, 80, 104);
    Append(d, payload);
    return d;
}

bool Decode(const Data& d, cr::Image& image)
{
    std::string error;
    image = {};
    return cr::DecodeDdsOrKtx(d.data(), d.size(), image, error);
}

bool Pixel(const cr::Image& image, int x, int y, int r, int g, int b, int a = 255)
{
    const uint8_t* p = &image.pixels[size_t(y * image.width + x) * 4];
    return p[0] == r && p[1] == g && p[2] == b && p[3] == a;
}

} // namespace

int main()
{
    cr::Image image;
    // BC1 block of solid red, cut to 3x2 by the image size.
    Data dds = Dds(3, 2, "DXT1");
    Append(dds, {0x00, 0xF8, 0x00, 0xF8, 0, 0, 0, 0});
    CHECK(Decode(dds, image) && image.width == 3 && image.height == 2 && Pixel(image, 2, 1, 255, 0, 0));

    // BC4 (DX10 header): both endpoints 200.
    Data bc4 = Dds(4, 4, "DX10", 80);
    Append(bc4, {200, 200, 0, 0, 0, 0, 0, 0});
    CHECK(Decode(bc4, image) && Pixel(image, 3, 3, 200, 0, 0));

    // BC5: flat normal, Z rebuilt.
    Data bc5 = Dds(4, 4, "ATI2");
    Append(bc5, {128, 128, 0, 0, 0, 0, 0, 0, 128, 128, 0, 0, 0, 0, 0, 0});
    CHECK(Decode(bc5, image) && Pixel(image, 0, 0, 128, 128, 255));

    // BC6H and BC7: all-zero blocks are valid input (reserved BC7 mode decodes to zero).
    for (uint32_t format : {95u, 98u}) {
        Data block = Dds(4, 4, "DX10", format);
        block.resize(block.size() + 16, 0);
        CHECK(Decode(block, image) && image.pixels.size() == 64);
    }

    // Uncompressed BGRA by bit masks.
    Data bgra = Dds(1, 1, "\0\0\0\0");
    Put(bgra, 80, 0x41);
    Put(bgra, 88, 32);
    Put(bgra, 92, 0x00ff0000);
    Put(bgra, 96, 0x0000ff00);
    Put(bgra, 100, 0x000000ff);
    Put(bgra, 104, 0xff000000);
    Append(bgra, {10, 20, 30, 40});
    CHECK(Decode(bgra, image) && Pixel(image, 0, 0, 30, 20, 10, 40));

    CHECK(Decode(Ktx1(nullptr), image) && Pixel(image, 0, 0, 255, 0, 0) && Pixel(image, 0, 1, 0, 255, 0));
    CHECK(Decode(Ktx1("S=r,T=u"), image) && Pixel(image, 0, 0, 0, 255, 0) && Pixel(image, 0, 1, 255, 0, 0));
    CHECK(Decode(Ktx2(37, 1, 1, {1, 2, 3, 4}), image) && Pixel(image, 0, 0, 1, 2, 3, 4));

    // Bad input: every truncation fails cleanly, as do huge sizes, offsets and unknown formats.
    for (const Data& file : {dds, bc4, Ktx1("S=r,T=u"), Ktx2(37, 1, 1, {1, 2, 3, 4})})
        for (size_t n = 0; n < file.size(); ++n) {
            const Data cut(file.begin(), file.begin() + n);
            CHECK(!Decode(cut, image));
        }
    CHECK(!Decode(Dds(0xFFFFFFFF, 0xFFFFFFFF, "DXT1"), image));
    CHECK(!Decode(Dds(4, 4, "ABCD"), image));
    Data farOffset = Ktx2(37, 1, 1, {1, 2, 3, 4});
    Put(farOffset, 80, 0xFFFFFFF0);
    Put(farOffset, 84, 0xFFFFFFFF);
    CHECK(!Decode(farOffset, image));
    Data basis = Ktx2(0, 1, 1, {1, 2, 3, 4});
    CHECK(!Decode(basis, image));

    std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
