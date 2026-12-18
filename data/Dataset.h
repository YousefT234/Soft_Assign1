#pragma once
#include <bits/stdc++.h>
#include "Matrix.h"
using namespace std;

// Dataset loading, cleaning, scaling, and stratified splitting.  (Owner: Member 3)
// Designed for tabular CSV datasets (e.g., Fetal Health CTG: 2126 rows, 21 features, 3 classes).

enum class ScalingMethod {
    NONE,
    ZSCORE,  // (x - mean) / std  computed strictly on X_train
    MINMAX   // (x - min) / (max - min) computed strictly on X_train
};

// Fits feature scaling statistics on training data only to prevent data leakage,
// then applies the exact same transformation to train, validation, and test splits.
class TabularScaler {
public:
    ScalingMethod method = ScalingMethod::ZSCORE;
    vector<double> center;  // mean (ZSCORE) or min (MINMAX)
    vector<double> scale;   // std (ZSCORE) or range (MINMAX)
    bool fitted = false;

    TabularScaler() = default;
    explicit TabularScaler(ScalingMethod m) : method(m) {}

    void fit(const Matrix& X_train) {
        if (X_train.rows == 0 || X_train.cols == 0)
            throw invalid_argument("TabularScaler::fit: X_train must be non-empty");

        int n = X_train.rows;
        int d = X_train.cols;
        center.assign(d, 0.0);
        scale.assign(d, 1.0);

        if (method == ScalingMethod::NONE) {
            fitted = true;
            return;
        }

        if (method == ScalingMethod::ZSCORE) {
            for (int j = 0; j < d; ++j) {
                double sum = 0.0;
                for (int i = 0; i < n; ++i) sum += X_train(i, j);
                center[j] = sum / n;

                double var = 0.0;
                for (int i = 0; i < n; ++i) {
                    double diff = X_train(i, j) - center[j];
                    var += diff * diff;
                }
                double s = sqrt(var / n);
                scale[j] = (s > 1e-12) ? s : 1.0;  // avoid division by zero on constant features
            }
        } else {  // MINMAX
            for (int j = 0; j < d; ++j) {
                double mn = X_train(0, j);
                double mx = X_train(0, j);
                for (int i = 1; i < n; ++i) {
                    mn = min(mn, X_train(i, j));
                    mx = max(mx, X_train(i, j));
                }
                center[j] = mn;
                double range = mx - mn;
                scale[j] = (range > 1e-12) ? range : 1.0;
            }
        }
        fitted = true;
    }

    Matrix transform(const Matrix& X) const {
        if (!fitted)
            throw logic_error("TabularScaler::transform: call fit() before transform()");
        if (X.rows == 0) return X;
        if (X.cols != (int)center.size())
            throw invalid_argument("TabularScaler::transform: feature count mismatch");

        if (method == ScalingMethod::NONE) return X;

        Matrix out(X.rows, X.cols);
        for (int i = 0; i < X.rows; ++i) {
            for (int j = 0; j < X.cols; ++j) {
                out(i, j) = (X(i, j) - center[j]) / scale[j];
            }
        }
        return out;
    }

    Matrix fit_transform(const Matrix& X_train) {
        fit(X_train);
        return transform(X_train);
    }
};

struct DatasetSplit {
    Matrix X_train, y_train;
    Matrix X_val, y_val;
    Matrix X_test, y_test;
    vector<string> class_names;
    bool is_classification = true;

    int n_features() const { return X_train.cols; }
    int n_outputs() const { return y_train.cols; }

    void print_summary() const {
        cout << "Dataset Split Summary\n" << string(50, '-') << "\n";
        cout << "Features: " << n_features() << " | Outputs: " << n_outputs() << "\n";
        cout << "Train: " << X_train.rows << " samples\n";
        cout << "Val:   " << X_val.rows << " samples\n";
        cout << "Test:  " << X_test.rows << " samples\n";
        if (is_classification && !class_names.empty()) {
            auto print_dist = [&](const string& label, const Matrix& y) {
                if (y.rows == 0) return;
                vector<int> counts(class_names.size(), 0);
                for (int i = 0; i < y.rows; ++i) {
                    if (y.cols == 1) {
                        int c = (y(i, 0) >= 0.5) ? 1 : 0;
                        if (c < (int)counts.size()) counts[c]++;
                    } else {
                        int best = 0;
                        for (int j = 1; j < y.cols; ++j) {
                            if (y(i, j) > y(i, best)) best = j;
                        }
                        counts[best]++;
                    }
                }
                cout << "  " << label << " distribution: ";
                for (size_t c = 0; c < class_names.size(); ++c) {
                    cout << class_names[c] << "=" << counts[c];
                    if (c + 1 < class_names.size()) cout << ", ";
                }
                cout << "\n";
            };
            print_dist("Train", y_train);
            print_dist("Val  ", y_val);
            print_dist("Test ", y_test);
        }
        cout << string(50, '-') << "\n";
    }
};

struct DatasetStats {
    int raw_rows = 0;
    int dropped_invalid_rows = 0;
    int dropped_duplicate_rows = 0;
    int valid_rows = 0;
};

class Dataset {
public:
    vector<string> feature_names;
    string target_name = "target";
    Matrix X;
    Matrix y;
    vector<int> labels;          // 0-based class index per row (classification only)
    vector<string> class_names;  // ordered unique target labels (classification only)
    bool is_classification = true;
    DatasetStats stats;

    int n_samples() const { return X.rows; }
    int n_features() const { return X.cols; }
    int n_outputs() const { return y.cols; }

    static Dataset load_csv(
        const string& path,
        bool classification = true,
        int target_col = -1,
        char delimiter = ',',
        bool has_header = true,
        bool drop_duplicates = false,
        const vector<int>& drop_cols = {}
    ) {
        ifstream in(path);
        if (!in.is_open())
            throw runtime_error("Dataset::load_csv: cannot open file '" + path + "'");

        Dataset ds;
        ds.is_classification = classification;

        string line;
        bool first_line = true;
        int total_cols = -1;
        int resolved_target_col = -1;
        vector<bool> skip_col;

        vector<vector<double>> raw_features;
        vector<string> raw_targets;
        vector<double> reg_targets;
        unordered_set<string> seen_rows;

        while (getline(in, line)) {
            if (first_line) {
                // Strip UTF-8 BOM if present
                if (line.size() >= 3 &&
                    (unsigned char)line[0] == 0xEF &&
                    (unsigned char)line[1] == 0xBB &&
                    (unsigned char)line[2] == 0xBF) {
                    line = line.substr(3);
                }
            }
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (trim(line).empty()) continue;

            vector<string> cells = parse_csv_line(line, delimiter);

            if (first_line) {
                first_line = false;
                total_cols = (int)cells.size();
                if (total_cols < 2)
                    throw runtime_error("Dataset::load_csv: expected at least 2 columns in '" + path + "'");

                resolved_target_col = (target_col < 0) ? (total_cols + target_col) : target_col;
                if (resolved_target_col < 0 || resolved_target_col >= total_cols)
                    throw invalid_argument("Dataset::load_csv: target_col out of range");

                skip_col.assign(total_cols, false);
                skip_col[resolved_target_col] = true;
                for (int dc : drop_cols) {
                    int idx = (dc < 0) ? (total_cols + dc) : dc;
                    if (idx >= 0 && idx < total_cols && idx != resolved_target_col) {
                        skip_col[idx] = true;
                    }
                }

                if (has_header) {
                    ds.target_name = trim(cells[resolved_target_col]);
                    for (int c = 0; c < total_cols; ++c) {
                        if (!skip_col[c]) ds.feature_names.push_back(trim(cells[c]));
                    }
                    if (ds.feature_names.empty())
                        throw invalid_argument("Dataset::load_csv: no feature columns left after dropping columns");
                    continue;
                } else {
                    ds.target_name = "target";
                    int f_idx = 0;
                    for (int c = 0; c < total_cols; ++c) {
                        if (!skip_col[c]) ds.feature_names.push_back("f" + to_string(f_idx++));
                    }
                    if (ds.feature_names.empty())
                        throw invalid_argument("Dataset::load_csv: no feature columns left after dropping columns");
                }
            }

            ds.stats.raw_rows++;
            if ((int)cells.size() != total_cols) {
                ds.stats.dropped_invalid_rows++;
                continue;
            }

            string target_tok = trim(cells[resolved_target_col]);
            if (is_missing_token(target_tok)) {
                ds.stats.dropped_invalid_rows++;
                continue;
            }

            double reg_val = 0.0;
            if (!classification && !try_parse_double(target_tok, reg_val)) {
                ds.stats.dropped_invalid_rows++;
                continue;
            }

            vector<double> feat_row;
            feat_row.reserve(ds.feature_names.size());
            bool row_ok = true;
            for (int c = 0; c < total_cols; ++c) {
                if (skip_col[c]) continue;
                string tok = trim(cells[c]);
                double v = 0.0;
                if (is_missing_token(tok) || !try_parse_double(tok, v)) {
                    row_ok = false;
                    break;
                }
                feat_row.push_back(v);
            }

            if (!row_ok) {
                ds.stats.dropped_invalid_rows++;
                continue;
            }

            if (drop_duplicates) {
                ostringstream key_os;
                key_os << setprecision(15);
                for (double v : feat_row) key_os << v << "|";
                key_os << target_tok;
                string key = key_os.str();
                if (!seen_rows.insert(key).second) {
                    ds.stats.dropped_duplicate_rows++;
                    continue;
                }
            }

            raw_features.push_back(move(feat_row));
            if (classification) raw_targets.push_back(move(target_tok));
            else reg_targets.push_back(reg_val);
        }

        if (raw_features.empty())
            throw runtime_error("Dataset::load_csv: no valid rows loaded from '" + path + "'");

        ds.stats.valid_rows = (int)raw_features.size();
        ds.X = Matrix(raw_features);

        if (classification) {
            encode_classification_targets(ds, raw_targets);
        } else {
            ds.y = Matrix((int)reg_targets.size(), 1);
            for (int i = 0; i < (int)reg_targets.size(); ++i) {
                ds.y(i, 0) = reg_targets[i];
            }
        }

        return ds;
    }

    DatasetSplit split_and_scale(
        double train_ratio = 0.70,
        double val_ratio = 0.15,
        ScalingMethod scaling = ScalingMethod::ZSCORE,
        unsigned seed = 42,
        bool stratified = true,
        TabularScaler* out_scaler = nullptr
    ) const {
        if (X.rows == 0)
            throw logic_error("Dataset::split_and_scale: dataset is empty");
        if (train_ratio <= 0.0 || val_ratio < 0.0 || train_ratio + val_ratio >= 1.0)
            throw invalid_argument("Dataset::split_and_scale: require train_ratio > 0, val_ratio >= 0, train_ratio + val_ratio < 1.0");

        double test_ratio = 1.0 - train_ratio - val_ratio;
        mt19937 rng(seed);

        vector<int> train_idx, val_idx, test_idx;

        if (is_classification && stratified && !labels.empty()) {
            int n_classes = (int)class_names.size();
            vector<vector<int>> buckets(n_classes);
            for (int i = 0; i < X.rows; ++i) buckets[labels[i]].push_back(i);

            for (int c = 0; c < n_classes; ++c) {
                auto& b = buckets[c];
                shuffle(b.begin(), b.end(), rng);
                int k = (int)b.size();
                if (k == 0) continue;

                int n_val = (val_ratio > 0.0) ? (int)round(k * val_ratio) : 0;
                int n_test = (int)round(k * test_ratio);

                // Keep at least 1 sample in train for each class present
                while (n_val + n_test >= k) {
                    if (n_val >= n_test && n_val > 0) n_val--;
                    else if (n_test > 0) n_test--;
                    else break;
                }
                int n_train = k - n_val - n_test;

                int pos = 0;
                for (int i = 0; i < n_train; ++i) train_idx.push_back(b[pos++]);
                for (int i = 0; i < n_val; ++i) val_idx.push_back(b[pos++]);
                for (int i = 0; i < n_test; ++i) test_idx.push_back(b[pos++]);
            }
            shuffle(train_idx.begin(), train_idx.end(), rng);
            shuffle(val_idx.begin(), val_idx.end(), rng);
            shuffle(test_idx.begin(), test_idx.end(), rng);
        } else {
            vector<int> all_idx(X.rows);
            iota(all_idx.begin(), all_idx.end(), 0);
            shuffle(all_idx.begin(), all_idx.end(), rng);

            int n_val = (val_ratio > 0.0) ? (int)round(X.rows * val_ratio) : 0;
            int n_test = (int)round(X.rows * test_ratio);
            while (n_val + n_test >= X.rows) {
                if (n_val >= n_test && n_val > 0) n_val--;
                else if (n_test > 0) n_test--;
                else break;
            }
            int n_train = X.rows - n_val - n_test;

            int pos = 0;
            train_idx.assign(all_idx.begin(), all_idx.begin() + n_train);
            pos += n_train;
            val_idx.assign(all_idx.begin() + pos, all_idx.begin() + pos + n_val);
            pos += n_val;
            test_idx.assign(all_idx.begin() + pos, all_idx.end());
        }

        DatasetSplit split;
        split.is_classification = is_classification;
        split.class_names = class_names;

        split.X_train = gather_rows(X, train_idx);
        split.y_train = gather_rows(y, train_idx);
        split.X_val = gather_rows(X, val_idx);
        split.y_val = gather_rows(y, val_idx);
        split.X_test = gather_rows(X, test_idx);
        split.y_test = gather_rows(y, test_idx);

        TabularScaler scaler(scaling);
        split.X_train = scaler.fit_transform(split.X_train);
        if (split.X_val.rows > 0) split.X_val = scaler.transform(split.X_val);
        if (split.X_test.rows > 0) split.X_test = scaler.transform(split.X_test);

        if (out_scaler != nullptr) *out_scaler = scaler;
        return split;
    }

    void print_info() const {
        cout << "Dataset Info\n" << string(50, '-') << "\n";
        cout << "Rows: " << stats.valid_rows << " valid"
             << " (raw=" << stats.raw_rows
             << ", dropped_invalid=" << stats.dropped_invalid_rows
             << ", dropped_duplicates=" << stats.dropped_duplicate_rows << ")\n";
        cout << "Features: " << n_features() << " | Target: " << target_name
             << " (" << (is_classification ? "classification" : "regression") << ")\n";

        if (is_classification && !class_names.empty()) {
            vector<int> counts(class_names.size(), 0);
            for (int lbl : labels) counts[lbl]++;
            cout << "Classes (" << class_names.size() << "):\n";
            for (size_t c = 0; c < class_names.size(); ++c) {
                double pct = 100.0 * counts[c] / max(1, stats.valid_rows);
                cout << "  [" << c << "] " << class_names[c]
                     << ": " << counts[c] << " (" << fixed << setprecision(1) << pct << "%)\n";
            }
        }
        cout << string(50, '-') << "\n";
    }

private:
    static string trim(const string& s) {
        size_t start = 0;
        while (start < s.size() && isspace((unsigned char)s[start])) start++;
        size_t end = s.size();
        while (end > start && isspace((unsigned char)s[end - 1])) end--;
        return s.substr(start, end - start);
    }

    static string to_lower_copy(string s) {
        for (char& c : s) c = (char)tolower((unsigned char)c);
        return s;
    }

    static bool is_missing_token(const string& tok) {
        if (tok.empty()) return true;
        string lo = to_lower_copy(tok);
        return lo == "na" || lo == "n/a" || lo == "nan" ||
               lo == "null" || lo == "none" || lo == "?";
    }

    static bool try_parse_double(const string& tok, double& out) {
        if (tok.empty()) return false;
        size_t pos = 0;
        try {
            out = stod(tok, &pos);
        } catch (const exception&) {
            return false;
        }
        return pos == tok.size() && isfinite(out);
    }

    static vector<string> parse_csv_line(const string& line, char delimiter) {
        vector<string> cells;
        string cur;
        bool in_quotes = false;
        for (size_t i = 0; i < line.size(); ++i) {
            char ch = line[i];
            if (in_quotes) {
                if (ch == '"') {
                    if (i + 1 < line.size() && line[i + 1] == '"') {
                        cur.push_back('"');
                        ++i;
                    } else {
                        in_quotes = false;
                    }
                } else {
                    cur.push_back(ch);
                }
            } else {
                if (ch == '"') {
                    in_quotes = true;
                } else if (ch == delimiter) {
                    cells.push_back(cur);
                    cur.clear();
                } else {
                    cur.push_back(ch);
                }
            }
        }
        cells.push_back(cur);
        return cells;
    }

    static void encode_classification_targets(Dataset& ds, const vector<string>& raw_targets) {
        // Group distinct numeric labels by numeric value if all targets parse as numbers
        // (so "1.0" < "2.0" < "3.0", and "1" matches "1.0"); otherwise sort strings lexicographically.
        bool all_numeric = true;
        vector<double> num_vals(raw_targets.size());
        for (size_t i = 0; i < raw_targets.size(); ++i) {
            if (!try_parse_double(raw_targets[i], num_vals[i])) {
                all_numeric = false;
                break;
            }
        }

        int n = (int)raw_targets.size();
        ds.labels.assign(n, 0);

        if (all_numeric) {
            map<double, string> val_to_name;
            for (size_t i = 0; i < raw_targets.size(); ++i) {
                if (val_to_name.find(num_vals[i]) == val_to_name.end()) {
                    val_to_name[num_vals[i]] = raw_targets[i];
                }
            }
            if (val_to_name.size() < 2)
                throw runtime_error("Dataset::load_csv: classification requires at least 2 distinct classes");

            map<double, int> val_to_idx;
            int idx = 0;
            for (const auto& kv : val_to_name) {
                val_to_idx[kv.first] = idx++;
                ds.class_names.push_back(kv.second);
            }
            for (int i = 0; i < n; ++i) {
                ds.labels[i] = val_to_idx[num_vals[i]];
            }
        } else {
            set<string> uniq(raw_targets.begin(), raw_targets.end());
            if (uniq.size() < 2)
                throw runtime_error("Dataset::load_csv: classification requires at least 2 distinct classes");

            unordered_map<string, int> str_to_idx;
            int idx = 0;
            for (const string& name : uniq) {
                str_to_idx[name] = idx++;
                ds.class_names.push_back(name);
            }
            for (int i = 0; i < n; ++i) {
                ds.labels[i] = str_to_idx[raw_targets[i]];
            }
        }

        int n_classes = (int)ds.class_names.size();
        ds.y = Matrix(n, n_classes, 0.0);
        for (int i = 0; i < n; ++i) {
            ds.y(i, ds.labels[i]) = 1.0;
        }
    }

    static Matrix gather_rows(const Matrix& M, const vector<int>& indices) {
        Matrix out((int)indices.size(), M.cols);
        for (int r = 0; r < (int)indices.size(); ++r) {
            int src = indices[r];
            for (int c = 0; c < M.cols; ++c) {
                out(r, c) = M(src, c);
            }
        }
        return out;
    }
};
