#pragma once
#include <bits/stdc++.h>
#include "NetworkConfig.h"
#include "DenseLayer.h"
using namespace std;

// JSON serialization and deserialization for trained neural networks.  (Owner: Member 3)
// Pure C++17 (no external JSON library). Uses 17 significant digits (max_digits10)
// so double weights and biases round-trip without precision loss.

namespace model_io_detail {

struct JsonValue {
    enum class Type { JNULL, BOOL, NUMBER, STRING, ARRAY, OBJECT };

    Type type = Type::JNULL;
    bool bool_val = false;
    double num_val = 0.0;
    string str_val;
    vector<JsonValue> arr_val;
    map<string, JsonValue> obj_val;

    const JsonValue& at(const string& key) const {
        if (type != Type::OBJECT)
            throw runtime_error("ModelIO JSON: expected object when reading key '" + key + "'");
        auto it = obj_val.find(key);
        if (it == obj_val.end())
            throw runtime_error("ModelIO JSON: missing required key '" + key + "'");
        return it->second;
    }

    double as_double() const {
        if (type != Type::NUMBER) throw runtime_error("ModelIO JSON: expected number");
        return num_val;
    }

    int as_int() const {
        double v = as_double();
        if (floor(v) != v || v < (double)INT_MIN || v > (double)INT_MAX)
            throw runtime_error("ModelIO JSON: expected integer");
        return (int)v;
    }

    unsigned as_uint() const {
        double v = as_double();
        if (floor(v) != v || v < 0.0 || v > (double)UINT_MAX)
            throw runtime_error("ModelIO JSON: expected unsigned integer");
        return (unsigned)v;
    }

    const string& as_string() const {
        if (type != Type::STRING) throw runtime_error("ModelIO JSON: expected string");
        return str_val;
    }

    const vector<JsonValue>& as_array() const {
        if (type != Type::ARRAY) throw runtime_error("ModelIO JSON: expected array");
        return arr_val;
    }
};

class JsonParser {
    const string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size() && isspace((unsigned char)src[pos])) pos++;
    }

    char peek() const {
        if (pos >= src.size()) throw runtime_error("ModelIO JSON: unexpected end of input");
        return src[pos];
    }

    char get() {
        char c = peek();
        pos++;
        return c;
    }

    void expect(char expected) {
        skip_ws();
        char c = get();
        if (c != expected)
            throw runtime_error(string("ModelIO JSON: expected '") + expected + "', got '" + c + "'");
    }

    string parse_string() {
        expect('"');
        string out;
        while (pos < src.size()) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                char esc = get();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default:
                        throw runtime_error("ModelIO JSON: unsupported escape sequence");
                }
            } else {
                out.push_back(c);
            }
        }
        throw runtime_error("ModelIO JSON: unterminated string");
    }

    JsonValue parse_number() {
        size_t start = pos;
        if (src[pos] == '-') pos++;
        while (pos < src.size() && isdigit((unsigned char)src[pos])) pos++;
        if (pos < src.size() && src[pos] == '.') {
            pos++;
            while (pos < src.size() && isdigit((unsigned char)src[pos])) pos++;
        }
        if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
            pos++;
            if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) pos++;
            while (pos < src.size() && isdigit((unsigned char)src[pos])) pos++;
        }
        string num_str = src.substr(start, pos - start);
        size_t used = 0;
        double val = 0.0;
        try {
            val = stod(num_str, &used);
        } catch (const exception&) {
            throw runtime_error("ModelIO JSON: invalid number '" + num_str + "'");
        }
        if (used != num_str.size() || !isfinite(val))
            throw runtime_error("ModelIO JSON: invalid number '" + num_str + "'");

        JsonValue v;
        v.type = JsonValue::Type::NUMBER;
        v.num_val = val;
        return v;
    }

    JsonValue parse_array() {
        expect('[');
        JsonValue arr;
        arr.type = JsonValue::Type::ARRAY;
        skip_ws();
        if (peek() == ']') {
            pos++;
            return arr;
        }
        while (true) {
            arr.arr_val.push_back(parse_value());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw runtime_error("ModelIO JSON: expected ',' or ']' in array");
        }
        return arr;
    }

    JsonValue parse_object() {
        expect('{');
        JsonValue obj;
        obj.type = JsonValue::Type::OBJECT;
        skip_ws();
        if (peek() == '}') {
            pos++;
            return obj;
        }
        while (true) {
            skip_ws();
            string key = parse_string();
            expect(':');
            obj.obj_val[move(key)] = parse_value();
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw runtime_error("ModelIO JSON: expected ',' or '}' in object");
        }
        return obj;
    }

    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::Type::STRING;
            v.str_val = parse_string();
            return v;
        }
        if (c == 't' && src.compare(pos, 4, "true") == 0) {
            pos += 4;
            JsonValue v;
            v.type = JsonValue::Type::BOOL;
            v.bool_val = true;
            return v;
        }
        if (c == 'f' && src.compare(pos, 5, "false") == 0) {
            pos += 5;
            JsonValue v;
            v.type = JsonValue::Type::BOOL;
            v.bool_val = false;
            return v;
        }
        if (c == 'n' && src.compare(pos, 4, "null") == 0) {
            pos += 4;
            return JsonValue{};
        }
        if (c == '-' || isdigit((unsigned char)c)) return parse_number();
        throw runtime_error(string("ModelIO JSON: unexpected character '") + c + "'");
    }

public:
    explicit JsonParser(const string& input) : src(input) {}

    JsonValue parse() {
        JsonValue root = parse_value();
        skip_ws();
        if (pos != src.size())
            throw runtime_error("ModelIO JSON: trailing content after JSON root");
        return root;
    }
};

inline string escape_json(const string& s) {
    string out = "\"";
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    out.push_back('"');
    return out;
}

inline string to_lower_str(string s) {
    for (char& c : s) c = (char)tolower((unsigned char)c);
    return s;
}

inline void write_matrix(ostream& os, const Matrix& m, const string& indent) {
    os << "{\n";
    os << indent << "  \"rows\": " << m.rows << ",\n";
    os << indent << "  \"cols\": " << m.cols << ",\n";
    os << indent << "  \"data\": [";
    for (size_t i = 0; i < m.data.size(); ++i) {
        if (!isfinite(m.data[i]))
            throw runtime_error("ModelIO::save: cannot serialize NaN or Inf weight/bias");
        if (i > 0) os << ", ";
        os << m.data[i];
    }
    os << "]\n" << indent << "}";
}

inline Matrix read_matrix(const JsonValue& j, int expected_rows, int expected_cols) {
    int r = j.at("rows").as_int();
    int c = j.at("cols").as_int();
    if (r != expected_rows || c != expected_cols) {
        throw runtime_error("ModelIO::load: matrix shape mismatch, expected (" +
                            to_string(expected_rows) + "x" + to_string(expected_cols) + "), got (" +
                            to_string(r) + "x" + to_string(c) + ")");
    }
    const auto& arr = j.at("data").as_array();
    if ((int)arr.size() != r * c) {
        throw runtime_error("ModelIO::load: matrix data length mismatch");
    }
    Matrix m(r, c);
    for (size_t i = 0; i < arr.size(); ++i) {
        m.data[i] = arr[i].as_double();
    }
    return m;
}

}  // namespace model_io_detail

class ModelIO {
public:
    static constexpr const char* FORMAT_VERSION = "soft_computing_nn_v1";

    static void save(const string& path, const NetworkConfig& config, const vector<DenseLayer>& layers) {
        config.validate();
        if (layers.size() + 1 != config.layer_sizes.size())
            throw logic_error("ModelIO::save: layers do not match config.layer_sizes");

        ofstream out(path);
        if (!out.is_open())
            throw runtime_error("ModelIO::save: cannot open file '" + path + "' for writing");

        out << setprecision(17);
        out << "{\n";
        out << "  \"format\": " << model_io_detail::escape_json(FORMAT_VERSION) << ",\n";

        out << "  \"config\": {\n";
        out << "    \"layer_sizes\": [";
        for (size_t i = 0; i < config.layer_sizes.size(); ++i) {
            if (i > 0) out << ", ";
            out << config.layer_sizes[i];
        }
        out << "],\n";

        out << "    \"activations\": [";
        for (size_t i = 0; i < config.activations.size(); ++i) {
            if (i > 0) out << ", ";
            out << model_io_detail::escape_json(config.activations[i]);
        }
        out << "],\n";

        out << "    \"weight_init\": " << model_io_detail::escape_json(config.weight_init) << ",\n";
        out << "    \"loss\": " << model_io_detail::escape_json(config.loss) << ",\n";
        out << "    \"learning_rate\": " << config.learning_rate << ",\n";
        out << "    \"epochs\": " << config.epochs << ",\n";
        out << "    \"batch_size\": " << config.batch_size << ",\n";
        out << "    \"seed\": " << config.seed << "\n";
        out << "  },\n";

        out << "  \"layers\": [\n";
        for (size_t i = 0; i < layers.size(); ++i) {
            const DenseLayer& l = layers[i];
            out << "    {\n";
            out << "      \"n_in\": " << l.n_in << ",\n";
            out << "      \"n_out\": " << l.n_out << ",\n";
            out << "      \"activation\": " << model_io_detail::escape_json(l.activation->name()) << ",\n";
            out << "      \"W\": ";
            model_io_detail::write_matrix(out, l.W, "      ");
            out << ",\n";
            out << "      \"b\": ";
            model_io_detail::write_matrix(out, l.b, "      ");
            out << "\n    }";
            if (i + 1 < layers.size()) out << ",";
            out << "\n";
        }
        out << "  ]\n";
        out << "}\n";

        if (!out.good())
            throw runtime_error("ModelIO::save: error while writing to '" + path + "'");
    }

    static void load(const string& path, NetworkConfig& out_config, vector<pair<Matrix, Matrix>>& out_params) {
        ifstream in(path);
        if (!in.is_open())
            throw runtime_error("ModelIO::load: cannot open file '" + path + "'");

        ostringstream ss;
        ss << in.rdbuf();
        string content = ss.str();
        if (content.empty())
            throw runtime_error("ModelIO::load: file '" + path + "' is empty");

        model_io_detail::JsonValue root = model_io_detail::JsonParser(content).parse();

        if (root.at("format").as_string() != FORMAT_VERSION)
            throw runtime_error("ModelIO::load: unsupported model format version");

        const auto& jcfg = root.at("config");
        NetworkConfig cfg;
        cfg.layer_sizes.clear();
        for (const auto& v : jcfg.at("layer_sizes").as_array()) {
            cfg.layer_sizes.push_back(v.as_int());
        }
        cfg.activations.clear();
        for (const auto& v : jcfg.at("activations").as_array()) {
            cfg.activations.push_back(v.as_string());
        }
        cfg.weight_init = jcfg.at("weight_init").as_string();
        cfg.loss = jcfg.at("loss").as_string();
        cfg.learning_rate = jcfg.at("learning_rate").as_double();
        cfg.epochs = jcfg.at("epochs").as_int();
        cfg.batch_size = jcfg.at("batch_size").as_int();
        cfg.seed = jcfg.at("seed").as_uint();
        cfg.validate();

        const auto& jlayers = root.at("layers").as_array();
        if (jlayers.size() + 1 != cfg.layer_sizes.size())
            throw runtime_error("ModelIO::load: layer count does not match layer_sizes");

        vector<pair<Matrix, Matrix>> params;
        params.reserve(jlayers.size());
        for (size_t i = 0; i < jlayers.size(); ++i) {
            const auto& jl = jlayers[i];
            int n_in = jl.at("n_in").as_int();
            int n_out = jl.at("n_out").as_int();
            if (n_in != cfg.layer_sizes[i] || n_out != cfg.layer_sizes[i + 1])
                throw runtime_error("ModelIO::load: layer dimensions mismatch at layer " + to_string(i));

            string act = model_io_detail::to_lower_str(jl.at("activation").as_string());
            if (act != model_io_detail::to_lower_str(cfg.activations[i]))
                throw runtime_error("ModelIO::load: layer activation mismatch at layer " + to_string(i));

            Matrix W = model_io_detail::read_matrix(jl.at("W"), n_in, n_out);
            Matrix b = model_io_detail::read_matrix(jl.at("b"), 1, n_out);
            params.emplace_back(move(W), move(b));
        }

        out_config = move(cfg);
        out_params = move(params);
    }
};
