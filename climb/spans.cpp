// Mark development tokens covered by exact spans also present in a training stream.
// Both inputs are native little-endian uint16 files. EOS terminates a document.
// A rolling index proposes matches. Only byte-for-byte comparisons can mark a token.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Token = std::uint16_t;
using Index = std::uint64_t;
constexpr Token eos = 32000;
constexpr Index base = 1000003;

std::vector<Token> read_tokens(const char* path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open token stream");
    std::streamoff size = input.tellg();
    if (size <= 0 || size % 2 != 0) throw std::runtime_error("invalid byte count");
    std::vector<Token> result(size / 2);
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(result.data()), size)) {
        throw std::runtime_error("truncated stream");
    }
    return result;
}

template <class Fn>
void windows(const std::vector<Token>& data, unsigned length, Fn visit) {
    Index factor = 1;
    for (unsigned i = 0; i < length; ++i) factor *= base;
    Index index = 0;
    std::size_t run = 0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (data[i] == eos) {
            index = 0;
            run = 0;
            continue;
        }
        index = index * base + data[i];
        if (++run > length) index -= data[i-length] * factor;
        if (run >= length) visit(i+1-length,index);
    }
}

std::vector<std::uint8_t> find_shared(const std::vector<Token>& dev,
                                      const std::vector<Token>& train, unsigned length) {
    if (dev.size() > 16000000) throw std::runtime_error("development sample too large");
    std::size_t count = 1024;
    while (count < dev.size()*2) count *= 2;
    std::vector<int> head(count,-1), next(dev.size(),-1);
    std::vector<std::uint8_t> mask(dev.size(),0);
    auto slot = [count](Index code) { return (code^(code>>32)) & (count-1); };
    windows(dev,length,[&](std::size_t offset,Index code) {
        auto s = slot(code);
        next[offset] = head[s];
        head[s] = static_cast<int>(offset);
    });
    windows(train,length,[&](std::size_t offset,Index code) {
        int* link = &head[slot(code)];
        while (*link != -1) {
            int i = *link;
            if (std::memcmp(dev.data()+i,train.data()+offset,length*sizeof(Token)) == 0) {
                std::fill_n(mask.data()+i,length,1);
                // Mark every copy in the held-out text only once, including overlaps.
                *link = next[i];
            } else {
                link = &next[i];
            }
        }
    });
    return mask;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::runtime_error("usage: spans DEV TRAIN WIDTH MASK");
        int size = std::stoi(argv[3]);
        if (size < 1 || size > 4096) throw std::runtime_error("invalid span width");
        auto mask = find_shared(read_tokens(argv[1]),read_tokens(argv[2]),size);
        std::ofstream output(argv[4],std::ios::binary);
        if (!output.write(reinterpret_cast<const char*>(mask.data()),mask.size())) {
            throw std::runtime_error("failed writing output");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
