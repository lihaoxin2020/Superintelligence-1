// Mark development tokens covered by exact spans also present in a training stream.
// Both inputs are native little-endian uint16 files. EOS terminates a document.
// A rolling index proposes matches. Only byte-for-byte comparisons can mark a token.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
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

// Each row is an independent, fixed-width sample with no EOS. Find its earliest
// occurrence in a packed file. Keep just the sample and one chunk of the file in RAM.
void first_occurrences(const char* sample_path, const char* stream_path,
                       const char* output_path, int width, bool require_all) {
    if (width < 1 || width > 4096) throw std::runtime_error("invalid width");
    const auto samples = read_tokens(sample_path);
    if (samples.size() % width || std::find(samples.begin(), samples.end(), eos) != samples.end()) {
        throw std::runtime_error("invalid sample rows");
    }
    const std::size_t rows = samples.size() / width;
    if (rows > 16000000) throw std::runtime_error("too many samples");
    std::size_t buckets = 1024;
    while (buckets < 4 * rows) buckets *= 2;
    auto slot = [buckets](Index code) { return (code^(code>>32)) & (buckets-1); };
    std::vector<int> head(buckets, -1), next(rows, -1);
    std::vector<Index> first(rows, static_cast<Index>(-1)), codes(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        Index code = 0;
        for (int j = 0; j < width; ++j) code = code*base + samples[i*width+j];
        codes[i] = code;
        const auto s = slot(code);
        next[i] = head[s];
        head[s] = static_cast<int>(i);
    }

    std::ifstream input(stream_path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open training stream");
    std::size_t remaining = rows, carry = 0;
    Index origin = 0;
    constexpr std::size_t chunk = 1u << 20;
    std::vector<Token> part;
    while (remaining) {
        part.resize(carry + chunk);
        input.read(reinterpret_cast<char*>(part.data() + carry), chunk*sizeof(Token));
        const auto bytes = input.gcount();
        if (input.bad() || bytes % 2) throw std::runtime_error("invalid training stream");
        if (bytes == 0) break;
        part.resize(carry + bytes/2);
        windows(part, width, [&](std::size_t offset, Index code) {
            int* link = &head[slot(code)];
            while (*link != -1) {
                const int i = *link;
                if (codes[i] == code &&
                    !std::memcmp(samples.data()+std::size_t(i)*width,
                                 part.data()+offset, width*sizeof(Token))) {
                    first[i] = origin + offset;
                    *link = next[i];
                    --remaining;
                } else {
                    link = &next[i];
                }
            }
        });
        carry = std::min(part.size(), std::size_t(width-1));
        origin += part.size() - carry;
        std::memmove(part.data(), part.data()+part.size()-carry, carry*sizeof(Token));
    }
    if (require_all && remaining) throw std::runtime_error("sample missing from supplied stream");
    std::ofstream output(output_path, std::ios::binary);
    if (!output.write(reinterpret_cast<const char*>(first.data()), first.size()*sizeof(Index))) {
        throw std::runtime_error("failed writing first positions");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 6 && (std::string(argv[1]) == "--first" || std::string(argv[1]) == "--lookup")) {
            first_occurrences(argv[2], argv[3], argv[5], std::stoi(argv[4]), std::string(argv[1]) == "--first");
            return 0;
        }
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
