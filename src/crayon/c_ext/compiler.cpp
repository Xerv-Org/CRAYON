#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <queue>
#include <string>
#include <utility>
#include <vector>

namespace {

struct TrieNode {
    int32_t token_id = -1;
    std::vector<std::pair<uint8_t, TrieNode *>> children;

    ~TrieNode() {
        for (auto &kv : children) {
            delete kv.second;
        }
    }

    TrieNode *get_or_create(uint8_t byte) {
        for (auto &kv : children) {
            if (kv.first == byte) return kv.second;
        }
        TrieNode *child = new TrieNode();
        children.emplace_back(byte, child);
        return child;
    }
};

class DATCompiler {
public:
    std::vector<int32_t> base;
    std::vector<int32_t> check;
    std::vector<int32_t> values;
    int32_t max_size = 0;
    int32_t nodes_used = 1;
    int32_t first_free = 1;

    DATCompiler() {
        resize(65536);
        base[0] = 1;
        check[0] = -1;
    }

    void resize(int32_t new_size) {
        if (new_size <= max_size) return;
        int32_t alloc = std::max(new_size, max_size * 2);
        base.resize(alloc, 0);
        check.resize(alloc, -1);
        values.resize(alloc, -1);
        max_size = alloc;
    }

    int32_t find_base(const std::vector<std::pair<uint8_t, TrieNode *>> &children) {
        uint8_t c0 = children[0].first;
        while (first_free < max_size && check[first_free] != -1) {
            first_free++;
        }
        int32_t b = std::max<int32_t>(1, first_free - static_cast<int32_t>(c0));

        for (;;) {
            int32_t max_needed = b + static_cast<int32_t>(children.back().first);
            if (max_needed >= max_size) {
                resize(max_needed + 1024);
            }

            if (check[b + static_cast<int32_t>(c0)] != -1) {
                b++;
                continue;
            }

            bool ok = true;
            for (size_t i = 1; i < children.size(); ++i) {
                if (check[b + static_cast<int32_t>(children[i].first)] != -1) {
                    ok = false;
                    break;
                }
            }
            if (ok) return b;
            b++;
        }
    }

    void build(const std::vector<std::pair<std::string, int32_t>> &entries) {
        TrieNode root;
        for (const auto &entry : entries) {
            if (entry.first.empty() || entry.second < 0) continue;
            TrieNode *cur = &root;
            for (unsigned char ch : entry.first) {
                cur = cur->get_or_create(static_cast<uint8_t>(ch));
            }
            if (cur->token_id == -1) {
                cur->token_id = entry.second;
            }
        }

        std::queue<std::pair<TrieNode *, int32_t>> q;
        q.emplace(&root, 0);

        while (!q.empty()) {
            auto [node, dat_idx] = q.front();
            q.pop();

            if (node->children.empty()) continue;

            std::sort(node->children.begin(), node->children.end(),
                      [](const auto &a, const auto &b) { return a.first < b.first; });

            int32_t b = find_base(node->children);
            base[dat_idx] = b;

            for (const auto &[byte, child] : node->children) {
                int32_t child_idx = b + static_cast<int32_t>(byte);
                check[child_idx] = dat_idx;
                if (child->token_id != -1) {
                    values[child_idx] = child->token_id;
                }
                if (child_idx + 1 > nodes_used) {
                    nodes_used = child_idx + 1;
                }
                q.emplace(child, child_idx);
            }
        }

        int32_t real_size = nodes_used;
        while (real_size > 1 && check[real_size - 1] == -1) {
            real_size--;
        }
        nodes_used = real_size;
    }

    std::string serialize() const {
        size_t n = static_cast<size_t>(nodes_used);
        size_t total = 12 + n * 3 * sizeof(int32_t);
        std::string out(total, '\0');
        char *dst = out.data();

        uint32_t magic = 0x59415243u;
        uint32_t version = 2u;
        uint32_t sz = static_cast<uint32_t>(nodes_used);
        std::memcpy(dst, &magic, 4);
        std::memcpy(dst + 4, &version, 4);
        std::memcpy(dst + 8, &sz, 4);

        size_t arr_bytes = n * sizeof(int32_t);
        std::memcpy(dst + 12, base.data(), arr_bytes);
        std::memcpy(dst + 12 + arr_bytes, check.data(), arr_bytes);
        std::memcpy(dst + 12 + 2 * arr_bytes, values.data(), arr_bytes);
        return out;
    }
};

bool extract_token_bytes(PyObject *obj, std::string &out) {
    if (PyBytes_Check(obj)) {
        char *buf = nullptr;
        Py_ssize_t len = 0;
        if (PyBytes_AsStringAndSize(obj, &buf, &len) != 0) return false;
        out.assign(buf, static_cast<size_t>(len));
        return true;
    }
    if (PyUnicode_Check(obj)) {
        Py_ssize_t len = 0;
        const char *buf = PyUnicode_AsUTF8AndSize(obj, &len);
        if (!buf) return false;
        out.assign(buf, static_cast<size_t>(len));
        return true;
    }
    return false;
}

bool parse_vocab(PyObject *vocab_obj, std::vector<std::pair<std::string, int32_t>> &entries) {
    if (PyList_Check(vocab_obj) || PyTuple_Check(vocab_obj)) {
        PyObject *seq = PySequence_Fast(vocab_obj, "Expected sequence");
        if (!seq) return false;
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
        PyObject **items = PySequence_Fast_ITEMS(seq);
        entries.reserve(static_cast<size_t>(n));
        std::string tok;
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (items[i] == Py_None) continue;
            if (!extract_token_bytes(items[i], tok)) {
                Py_DECREF(seq);
                PyErr_SetString(PyExc_TypeError, "Vocabulary entries must be str, bytes, or None");
                return false;
            }
            if (!tok.empty()) {
                entries.emplace_back(std::move(tok), static_cast<int32_t>(i));
            }
        }
        Py_DECREF(seq);
        return true;
    }

    if (PyDict_Check(vocab_obj)) {
        entries.reserve(static_cast<size_t>(PyDict_Size(vocab_obj)));
        PyObject *key = nullptr;
        PyObject *val = nullptr;
        Py_ssize_t pos = 0;
        std::string tok;
        while (PyDict_Next(vocab_obj, &pos, &key, &val)) {
            if (!extract_token_bytes(key, tok)) {
                PyErr_SetString(PyExc_TypeError, "Vocabulary dict keys must be str or bytes");
                return false;
            }
            long tid = PyLong_AsLong(val);
            if (tid == -1 && PyErr_Occurred()) return false;
            if (!tok.empty() && tid >= 0) {
                entries.emplace_back(std::move(tok), static_cast<int32_t>(tid));
            }
        }
        std::sort(entries.begin(), entries.end(),
                  [](const auto &a, const auto &b) { return a.second < b.second; });
        return true;
    }

    PyErr_SetString(PyExc_TypeError, "vocab must be a list, tuple, or dict");
    return false;
}

PyObject *py_compile_dat(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *vocab_obj = nullptr;
    const char *out_path = nullptr;
    if (!PyArg_ParseTuple(args, "Os", &vocab_obj, &out_path)) return nullptr;

    std::vector<std::pair<std::string, int32_t>> entries;
    if (!parse_vocab(vocab_obj, entries)) return nullptr;

    auto t0 = std::chrono::high_resolution_clock::now();
    int32_t node_count = 0;
    bool write_ok = false;

    Py_BEGIN_ALLOW_THREADS
    DATCompiler compiler;
    compiler.build(entries);
    node_count = compiler.nodes_used;
    std::string blob = compiler.serialize();
    std::ofstream out(out_path, std::ios::binary);
    if (out.is_open()) {
        out.write(blob.data(), static_cast<std::streamsize>(blob.size()));
        write_ok = out.good();
    }
    Py_END_ALLOW_THREADS

    if (!write_ok) {
        PyErr_Format(PyExc_OSError, "Failed to write DAT file: %s", out_path);
        return nullptr;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    PyObject *res = PyDict_New();
    if (!res) return nullptr;
    PyObject *v_sz = PyLong_FromSize_t(entries.size());
    PyObject *n_cnt = PyLong_FromLong(node_count);
    PyObject *path_obj = PyUnicode_FromString(out_path);
    PyObject *time_obj = PyFloat_FromDouble(ms);
    if (!v_sz || !n_cnt || !path_obj || !time_obj) {
        Py_XDECREF(v_sz);
        Py_XDECREF(n_cnt);
        Py_XDECREF(path_obj);
        Py_XDECREF(time_obj);
        Py_DECREF(res);
        return nullptr;
    }
    PyDict_SetItemString(res, "vocab_size", v_sz);
    PyDict_SetItemString(res, "node_count", n_cnt);
    PyDict_SetItemString(res, "output_path", path_obj);
    PyDict_SetItemString(res, "build_time_ms", time_obj);
    Py_DECREF(v_sz);
    Py_DECREF(n_cnt);
    Py_DECREF(path_obj);
    Py_DECREF(time_obj);
    return res;
}

PyObject *py_compile_dat_bytes(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *vocab_obj = nullptr;
    if (!PyArg_ParseTuple(args, "O", &vocab_obj)) return nullptr;

    std::vector<std::pair<std::string, int32_t>> entries;
    if (!parse_vocab(vocab_obj, entries)) return nullptr;

    std::string blob;
    Py_BEGIN_ALLOW_THREADS
    DATCompiler compiler;
    compiler.build(entries);
    blob = compiler.serialize();
    Py_END_ALLOW_THREADS

    return PyBytes_FromStringAndSize(blob.data(), static_cast<Py_ssize_t>(blob.size()));
}

PyObject *py_get_version(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    return PyUnicode_FromString("3.0.0-byov");
}

PyMethodDef CompilerMethods[] = {
    {"compile_dat", py_compile_dat, METH_VARARGS, "Compile vocabulary into a .dat file."},
    {"compile_dat_bytes", py_compile_dat_bytes, METH_VARARGS, "Compile vocabulary into serialized DAT bytes."},
    {"get_version", py_get_version, METH_NOARGS, "Return compiler version string."},
    {nullptr, nullptr, 0, nullptr}
};

struct PyModuleDef compiler_module = {
    PyModuleDef_HEAD_INIT,
    "crayon_compiler",
    "CRAYON Fast C++17 Double-Array Trie Compiler",
    -1,
    CompilerMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr
};

} // namespace

PyMODINIT_FUNC PyInit_crayon_compiler(void) {
    return PyModule_Create(&compiler_module);
}
