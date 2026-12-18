#pragma once
#include <bits/stdc++.h>
#include "Matrix.h"
using namespace std;

// Evaluation metrics for classification and regression.  (Owner: Member 3)
// Returns consistent metric keys ("accuracy", "macro_f1", "mse", "rmse", ...)
// used directly by NeuralNetwork::evaluate() and NeuroGeneticTuner::make_nn_evaluator().
class Metrics {
public:
    // Convert network outputs to 0-based class indices:
    //   - cols >= 2: argmax over each row (one-hot / softmax probabilities)
    //   - cols == 1: binary threshold at 0.5 (sigmoid single output)
    static vector<int> to_class_indices(const Matrix& M) {
        if (M.rows == 0 || M.cols == 0)
            throw invalid_argument("Metrics::to_class_indices: matrix must be non-empty");
        vector<int> idx(M.rows, 0);
        for (int i = 0; i < M.rows; ++i) {
            if (M.cols == 1) {
                idx[i] = (M(i, 0) >= 0.5) ? 1 : 0;
            } else {
                int best = 0;
                for (int j = 1; j < M.cols; ++j) {
                    if (M(i, j) > M(i, best)) best = j;
                }
                idx[i] = best;
            }
        }
        return idx;
    }

    static vector<vector<int>> confusion_matrix(const Matrix& y_true, const Matrix& y_pred) {
        validate_same_shape(y_true, y_pred);
        int n_classes = (y_true.cols == 1) ? 2 : y_true.cols;
        vector<int> t_idx = to_class_indices(y_true);
        vector<int> p_idx = to_class_indices(y_pred);
        vector<vector<int>> cm(n_classes, vector<int>(n_classes, 0));
        for (int i = 0; i < y_true.rows; ++i) {
            cm[t_idx[i]][p_idx[i]]++;
        }
        return cm;
    }

    static void print_confusion_matrix(const vector<vector<int>>& cm, const vector<string>& class_names = {}) {
        int C = (int)cm.size();
        cout << "Confusion Matrix (rows = actual, cols = predicted)\n";
        cout << setw(14) << " ";
        for (int j = 0; j < C; ++j) {
            string name = (j < (int)class_names.size()) ? class_names[j] : ("C" + to_string(j));
            cout << setw(12) << name;
        }
        cout << "\n";
        for (int i = 0; i < C; ++i) {
            string name = (i < (int)class_names.size()) ? class_names[i] : ("C" + to_string(i));
            cout << setw(14) << name;
            for (int j = 0; j < C; ++j) {
                cout << setw(12) << cm[i][j];
            }
            cout << "\n";
        }
    }

    static double accuracy(const Matrix& y_true, const Matrix& y_pred) {
        validate_same_shape(y_true, y_pred);
        vector<int> t_idx = to_class_indices(y_true);
        vector<int> p_idx = to_class_indices(y_pred);
        int correct = 0;
        for (int i = 0; i < y_true.rows; ++i) {
            if (t_idx[i] == p_idx[i]) correct++;
        }
        return (double)correct / y_true.rows;
    }

    struct ClassSummary {
        double macro_precision = 0.0;
        double macro_recall = 0.0;
        double macro_f1 = 0.0;
        double weighted_f1 = 0.0;
    };

    static ClassSummary classification_summary(const vector<vector<int>>& cm) {
        int C = (int)cm.size();
        int total = 0;
        for (int i = 0; i < C; ++i)
            for (int j = 0; j < C; ++j) total += cm[i][j];

        ClassSummary s;
        if (C == 0 || total == 0) return s;

        for (int c = 0; c < C; ++c) {
            int tp = cm[c][c];
            int fp = 0;
            int fn = 0;
            for (int i = 0; i < C; ++i) {
                if (i != c) {
                    fp += cm[i][c];
                    fn += cm[c][i];
                }
            }
            int support = tp + fn;
            double prec = (tp + fp > 0) ? (double)tp / (tp + fp) : 0.0;
            double rec = (tp + fn > 0) ? (double)tp / (tp + fn) : 0.0;
            double f1 = (prec + rec > 0.0) ? (2.0 * prec * rec / (prec + rec)) : 0.0;

            s.macro_precision += prec;
            s.macro_recall += rec;
            s.macro_f1 += f1;
            s.weighted_f1 += f1 * support;
        }
        s.macro_precision /= C;
        s.macro_recall /= C;
        s.macro_f1 /= C;
        s.weighted_f1 /= total;
        return s;
    }

    static double cross_entropy(const Matrix& y_true, const Matrix& y_pred) {
        validate_same_shape(y_true, y_pred);
        const double eps = 1e-12;
        double sum = 0.0;
        if (y_true.cols == 1) {
            for (int i = 0; i < y_true.rows; ++i) {
                double p = max(eps, min(1.0 - eps, y_pred(i, 0)));
                double y = y_true(i, 0);
                sum -= y * log(p) + (1.0 - y) * log(1.0 - p);
            }
        } else {
            for (int i = 0; i < y_true.rows; ++i) {
                for (int j = 0; j < y_true.cols; ++j) {
                    if (y_true(i, j) > 0.0) {
                        double p = max(eps, min(1.0 - eps, y_pred(i, j)));
                        sum -= y_true(i, j) * log(p);
                    }
                }
            }
        }
        return sum / y_true.rows;
    }

    static double mse(const Matrix& y_true, const Matrix& y_pred) {
        validate_same_shape(y_true, y_pred);
        double sum = 0.0;
        size_t total = y_true.data.size();
        for (size_t i = 0; i < total; ++i) {
            double diff = y_pred.data[i] - y_true.data[i];
            sum += diff * diff;
        }
        return sum / (double)total;
    }

    static double rmse(const Matrix& y_true, const Matrix& y_pred) {
        return sqrt(mse(y_true, y_pred));
    }

    static double mae(const Matrix& y_true, const Matrix& y_pred) {
        validate_same_shape(y_true, y_pred);
        double sum = 0.0;
        size_t total = y_true.data.size();
        for (size_t i = 0; i < total; ++i) {
            sum += fabs(y_pred.data[i] - y_true.data[i]);
        }
        return sum / (double)total;
    }

    static double r2_score(const Matrix& y_true, const Matrix& y_pred) {
        validate_same_shape(y_true, y_pred);
        size_t total = y_true.data.size();
        double mean = 0.0;
        for (double v : y_true.data) mean += v;
        mean /= (double)total;

        double ss_res = 0.0, ss_tot = 0.0;
        for (size_t i = 0; i < total; ++i) {
            double err = y_true.data[i] - y_pred.data[i];
            double dev = y_true.data[i] - mean;
            ss_res += err * err;
            ss_tot += dev * dev;
        }
        if (ss_tot <= 1e-12) return 0.0;
        return 1.0 - (ss_res / ss_tot);
    }

    static map<string, double> evaluate(
        const Matrix& y_true,
        const Matrix& y_pred,
        const string& loss_name,
        const string& output_activation
    ) {
        validate_same_shape(y_true, y_pred);
        map<string, double> out;

        double m_mse = mse(y_true, y_pred);
        out["mse"] = m_mse;
        out["rmse"] = sqrt(m_mse);
        out["mae"] = mae(y_true, y_pred);

        bool is_cls = (output_activation == "softmax" ||
                       loss_name == "cross_entropy" ||
                       y_true.cols > 1 ||
                       output_activation == "sigmoid");

        if (is_cls) {
            auto cm = confusion_matrix(y_true, y_pred);
            auto cs = classification_summary(cm);
            double ce = cross_entropy(y_true, y_pred);
            out["accuracy"] = accuracy(y_true, y_pred);
            out["macro_precision"] = cs.macro_precision;
            out["macro_recall"] = cs.macro_recall;
            out["macro_f1"] = cs.macro_f1;
            out["weighted_f1"] = cs.weighted_f1;
            out["cross_entropy"] = ce;
            out["loss"] = (loss_name == "cross_entropy") ? ce : m_mse;
        } else {
            out["r2"] = r2_score(y_true, y_pred);
            out["loss"] = m_mse;
        }
        return out;
    }

private:
    static void validate_same_shape(const Matrix& y_true, const Matrix& y_pred) {
        if (y_true.rows == 0 || y_true.cols == 0)
            throw invalid_argument("Metrics: y_true must be non-empty");
        if (y_true.rows != y_pred.rows || y_true.cols != y_pred.cols)
            throw invalid_argument("Metrics: shape mismatch between y_true " + y_true.shape() +
                                   " and y_pred " + y_pred.shape());
    }
};
