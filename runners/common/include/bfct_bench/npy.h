// Memory-mapped files and .npy arrays (format version 1.0, little-endian, C order).
//
// Arrays of the problem directory are mapped read-only and used in place;
// runner outputs are written with write_npy().
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bfct_bench {

// A read-only memory mapping of a whole file.
class MappedFile {
   public:
    explicit MappedFile(const std::string& path, bool populate = false) : path_(path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error(path + ": cannot open");
        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error(path + ": cannot stat");
        }
        size_ = static_cast<size_t>(st.st_size);
        if (size_ > 0) {
            int flags = MAP_PRIVATE | (populate ? MAP_POPULATE : 0);
            void* p = ::mmap(nullptr, size_, PROT_READ, flags, fd, 0);
            if (p == MAP_FAILED) {
                ::close(fd);
                throw std::runtime_error(path + ": mmap failed");
            }
            data_ = static_cast<const uint8_t*>(p);
        }
        ::close(fd);
    }
    ~MappedFile() {
        if (data_) ::munmap(const_cast<uint8_t*>(data_), size_);
    }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    const std::string& path() const { return path_; }

   private:
    std::string path_;
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
};

// A mapped .npy array: its dtype descriptor (e.g. "<i8"), shape and data.
struct NpyArray {
    std::shared_ptr<MappedFile> file;
    std::string descr;
    std::vector<size_t> shape;
    const uint8_t* data = nullptr;

    size_t count() const {
        size_t n = 1;
        for (size_t s : shape) n *= s;
        return n;
    }
    template <typename T>
    const T* as() const {
        return reinterpret_cast<const T*>(data);
    }
};

namespace detail {

// Value of `key` in the header dict, as raw text up to the next ',' at depth 0.
inline std::string npy_header_field(const std::string& header, const std::string& key) {
    size_t pos = header.find("'" + key + "'");
    if (pos == std::string::npos) throw std::runtime_error("npy header lacks " + key);
    pos = header.find(':', pos) + 1;
    while (pos < header.size() && header[pos] == ' ') ++pos;
    int depth = 0;
    size_t end = pos;
    for (; end < header.size(); ++end) {
        char c = header[end];
        if (c == '(') ++depth;
        if (c == ')') --depth;
        if ((c == ',' || c == '}') && depth == 0) break;
    }
    return header.substr(pos, end - pos);
}

inline std::vector<size_t> npy_parse_shape(const std::string& text) {
    std::vector<size_t> shape;
    size_t i = text.find('(');
    if (i == std::string::npos) throw std::runtime_error("npy header: bad shape " + text);
    ++i;
    while (i < text.size() && text[i] != ')') {
        if (text[i] >= '0' && text[i] <= '9') {
            size_t v = 0;
            while (i < text.size() && text[i] >= '0' && text[i] <= '9') v = v * 10 + (text[i++] - '0');
            shape.push_back(v);
        } else {
            ++i;
        }
    }
    return shape;
}

}  // namespace detail

// Parse a mapped .npy file in place. Throws unless it is version 1.0, C order
// and little-endian (or byte-sized), and unless its dtype is `expected_descr`
// when one is given.
inline NpyArray parse_npy(std::shared_ptr<MappedFile> file, const std::string& expected_descr = "") {
    const std::string& path = file->path();
    NpyArray arr;
    arr.file = std::move(file);
    const uint8_t* p = arr.file->data();
    size_t size = arr.file->size();
    if (size < 10 || std::memcmp(p, "\x93NUMPY", 6) != 0) throw std::runtime_error(path + ": not a .npy file");
    if (p[6] != 1 || p[7] != 0) throw std::runtime_error(path + ": npy version is not 1.0");
    size_t header_len = p[8] | (static_cast<size_t>(p[9]) << 8);
    if (10 + header_len > size) throw std::runtime_error(path + ": truncated header");
    std::string header(reinterpret_cast<const char*>(p + 10), header_len);
    std::string descr = detail::npy_header_field(header, "descr");
    if (descr.size() < 2) throw std::runtime_error(path + ": bad descr");
    arr.descr = descr.substr(1, descr.size() - 2);  // strip quotes
    if (arr.descr[0] == '|') arr.descr[0] = '<';     // byte-sized types have no byte order
    if (arr.descr[0] != '<') throw std::runtime_error(path + ": not little-endian (" + arr.descr + ")");
    if (detail::npy_header_field(header, "fortran_order") != "False") throw std::runtime_error(path + ": not C order");
    arr.shape = detail::npy_parse_shape(detail::npy_header_field(header, "shape"));
    arr.data = p + 10 + header_len;
    size_t item = std::stoul(arr.descr.substr(2));
    if (10 + header_len + arr.count() * item != size) throw std::runtime_error(path + ": size does not match its header");
    if (!expected_descr.empty() && arr.descr != expected_descr)
        throw std::runtime_error(path + ": dtype " + arr.descr + ", expected " + expected_descr);
    return arr;
}

// Map a .npy file and parse it (parse_npy).
inline NpyArray read_npy(const std::string& path, const std::string& expected_descr = "") {
    return parse_npy(std::make_shared<MappedFile>(path), expected_descr);
}

template <typename T>
struct NpyDescr;
template <>
struct NpyDescr<int64_t> {
    static constexpr const char* value = "<i8";
};
template <>
struct NpyDescr<double> {
    static constexpr const char* value = "<f8";
};

// Write a C-order .npy file (version 1.0).
template <typename T>
void write_npy(const std::string& path, const T* data, const std::vector<size_t>& shape) {
    std::string dims;
    size_t count = 1;
    for (size_t s : shape) {
        dims += std::to_string(s) + ",";
        count *= s;
    }
    if (shape.size() > 1) dims.pop_back();  // "(3,)" for 1-D, "(3,4)" otherwise
    std::string header = std::string("{'descr': '") + NpyDescr<T>::value +
                         "', 'fortran_order': False, 'shape': (" + dims + "), }";
    // Pad so that magic + length + header is a multiple of 64 and ends in '\n'.
    size_t total = 10 + header.size() + 1;
    header.append((64 - total % 64) % 64, ' ');
    header.push_back('\n');
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error(path + ": cannot write");
    out.write("\x93NUMPY\x01\x00", 8);
    uint16_t len = static_cast<uint16_t>(header.size());
    char len_bytes[2] = {static_cast<char>(len & 0xff), static_cast<char>(len >> 8)};
    out.write(len_bytes, 2);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    out.close();  // flushes; a failed flush sets failbit
    if (!out) throw std::runtime_error(path + ": write failed");
}

}  // namespace bfct_bench
