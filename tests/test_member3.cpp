// Checks for Member 3's part: Dataset loading/scaling/splitting, Metrics,
// NeuralNetwork::predict()/evaluate()/save()/load(), and JSON ModelIO.
// Build target: test_member3   (see CMakeLists.txt)
#include <bits/stdc++.h>
#include "Dataset.h"
#include "Metrics.h"
#include "NeuralNetwork.h"
using namespace std;

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (cond) cout << "  ok   " << #cond << "\n";                   \
        else { cout << "  FAIL " << #cond << "\n"; failures++; }        \
    } while (0)

static bool near(double a, double b, double eps = 1e-9) { return fabs(a - b) < eps; }

int main() {
    cout << "1. CSV loading, cleaning, deduplication, and One-Hot encoding\n";
    const string csv_path = "tmp_member3_cls.csv";
    {
        ofstream f(csv_path);
        f << "f1,f2,f3,f4,fetal_health\n";
        // 8 rows of class 1.0, 4 rows of class 2.0, 3 rows of class 3.0 = 15 valid rows
        f << "120,0.002,10,50,1.0\n";
        f << "122,0.003,12,52,1.0\n";
        f << "124,0.004,11,54,1.0\n";
        f << "126,0.005,13,56,1.0\n";
        f << "128,0.006,14,58,1.0\n";
        f << "130,0.007,15,60,1.0\n";
        f << "132,0.008,16,62,1.0\n";
        f << "134,0.009,17,64,1.0\n";
        f << "140,0.001,20,70,2.0\n";
        f << "142,0.002,21,72,2.0\n";
        f << "144,0.001,22,74,2.0\n";
        f << "146,0.002,23,76,2.0\n";
        f << "155,0.000,30,85,3.0\n";
        f << "158,0.000,32,88,3.0\n";
        f << "160,0.000,34,90,3.0\n";
        // Duplicate of row 1:
        f << "120,0.002,10,50,1.0\n";
        // Invalid/missing row:
        f << "130,NA,15,60,1.0\n";
    }

    Dataset ds = Dataset::load_csv(csv_path, true, -1, ',', true, true);
    ds.print_info();
    CHECK(ds.n_samples() == 15);
    CHECK(ds.n_features() == 4);
    CHECK(ds.n_outputs() == 3);
    CHECK(ds.stats.dropped_invalid_rows == 1);
    CHECK(ds.stats.dropped_duplicate_rows == 1);
    CHECK(ds.class_names == vector<string>({"1.0", "2.0", "3.0"}));
    CHECK(ds.y(0, 0) == 1.0 && ds.y(0, 1) == 0.0);
    CHECK(ds.y(8, 1) == 1.0);
    CHECK(ds.y(12, 2) == 1.0);

    cout << "2. Stratified split and Z-score / Min-Max scaling (fit on train only)\n";
    TabularScaler scaler;
    DatasetSplit split = ds.split_and_scale(0.60, 0.20, ScalingMethod::ZSCORE, 42, true, &scaler);
    split.print_summary();
    CHECK(split.X_train.rows + split.X_val.rows + split.X_test.rows == 15);
    CHECK(split.X_train.rows > 0 && split.X_val.rows > 0 && split.X_test.rows > 0);

    // Mean of each column on X_train should be ~0, std ~1
    bool zscore_ok = true;
    for (int j = 0; j < split.n_features(); ++j) {
        double mean = 0.0;
        for (int i = 0; i < split.X_train.rows; ++i) mean += split.X_train(i, j);
        mean /= split.X_train.rows;
        double var = 0.0;
        for (int i = 0; i < split.X_train.rows; ++i) {
            double d = split.X_train(i, j) - mean;
            var += d * d;
        }
        double std_dev = sqrt(var / split.X_train.rows);
        if (!near(mean, 0.0, 1e-9) || !near(std_dev, 1.0, 1e-9)) zscore_ok = false;
    }
    CHECK(zscore_ok);

    DatasetSplit mm_split = ds.split_and_scale(0.60, 0.20, ScalingMethod::MINMAX, 42, true);
    bool minmax_ok = true;
    for (double v : mm_split.X_train.data) {
        if (v < -1e-12 || v > 1.0 + 1e-12) minmax_ok = false;
    }
    CHECK(minmax_ok);

    // Constant column should not produce NaN during scaling
    Matrix const_X({{5.0, 1.0}, {5.0, 3.0}});
    TabularScaler const_scaler(ScalingMethod::ZSCORE);
    Matrix scaled_const = const_scaler.fit_transform(const_X);
    CHECK(!isnan(scaled_const(0, 0)) && scaled_const(0, 0) == 0.0);

    cout << "3. Classification & regression metrics\n";
    Matrix y_true({{1, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}});
    Matrix y_pred({{0.9, 0.05, 0.05}, {0.2, 0.7, 0.1}, {0.1, 0.8, 0.1}, {0.05, 0.05, 0.9}});
    auto cm = Metrics::confusion_matrix(y_true, y_pred);
    Metrics::print_confusion_matrix(cm, ds.class_names);
    CHECK(cm[0][0] == 1 && cm[0][1] == 1 && cm[1][1] == 1 && cm[2][2] == 1);
    CHECK(near(Metrics::accuracy(y_true, y_pred), 0.75));
    auto cls_sum = Metrics::classification_summary(cm);
    CHECK(cls_sum.macro_f1 > 0.70 && cls_sum.macro_f1 < 0.90);

    Matrix ry_true(vector<vector<double>>{{2.0}, {4.0}, {6.0}});
    Matrix ry_pred(vector<vector<double>>{{2.0}, {5.0}, {5.0}});
    CHECK(near(Metrics::mse(ry_true, ry_pred), 2.0 / 3.0));
    CHECK(near(Metrics::rmse(ry_true, ry_pred), sqrt(2.0 / 3.0)));
    CHECK(near(Metrics::mae(ry_true, ry_pred), 2.0 / 3.0));
    CHECK(near(Metrics::r2_score(ry_true, ry_pred), 0.75));

    cout << "4. NeuralNetwork::predict(), predict_classes(), evaluate()\n";
    NetworkConfig cfg;
    cfg.layer_sizes = {4, 6, 5, 3};
    cfg.activations = {"relu", "tanh", "softmax"};
    cfg.loss = "cross_entropy";
    cfg.learning_rate = 0.00375;
    cfg.epochs = 125;
    cfg.batch_size = 16;
    cfg.seed = 777;

    NeuralNetwork net(cfg);
    // Simulate post-training weight changes so save/load does not rely on seed re-init
    net.layers[0].W(0, 0) += 0.4321987654321;
    net.layers[1].b(0, 2) -= 0.1234567890123;

    Matrix preds = net.predict(split.X_test);
    CHECK(preds.rows == split.X_test.rows && preds.cols == 3);
    auto pred_cls = net.predict_classes(split.X_test);
    CHECK((int)pred_cls.size() == split.X_test.rows);

    auto eval_map = net.evaluate(split.X_test, split.y_test);
    CHECK(eval_map.count("accuracy") == 1);
    CHECK(eval_map.count("macro_f1") == 1);
    CHECK(eval_map.count("cross_entropy") == 1);
    CHECK(eval_map.count("loss") == 1);

    cout << "5. JSON save() and load() exact round-trip\n";
    const string model_path = "tmp_member3_model.json";
    net.save(model_path);
    NeuralNetwork loaded = NeuralNetwork::load(model_path);

    CHECK(loaded.config.layer_sizes == net.config.layer_sizes);
    CHECK(loaded.config.activations == net.config.activations);
    CHECK(loaded.config.weight_init == net.config.weight_init);
    CHECK(loaded.config.loss == net.config.loss);
    CHECK(near(loaded.config.learning_rate, net.config.learning_rate, 1e-12));
    CHECK(loaded.config.epochs == net.config.epochs);
    CHECK(loaded.config.batch_size == net.config.batch_size);
    CHECK(loaded.config.seed == net.config.seed);

    bool weights_match = true;
    for (size_t l = 0; l < net.layers.size(); ++l) {
        for (size_t i = 0; i < net.layers[l].W.data.size(); ++i)
            weights_match &= near(net.layers[l].W.data[i], loaded.layers[l].W.data[i], 1e-12);
        for (size_t i = 0; i < net.layers[l].b.data.size(); ++i)
            weights_match &= near(net.layers[l].b.data[i], loaded.layers[l].b.data[i], 1e-12);
    }
    CHECK(weights_match);

    Matrix loaded_preds = loaded.predict(split.X_test);
    bool preds_match = (preds.data.size() == loaded_preds.data.size());
    for (size_t i = 0; i < preds.data.size(); ++i) {
        preds_match &= near(preds.data[i], loaded_preds.data[i], 1e-12);
    }
    CHECK(preds_match);
    CHECK(near(loaded.evaluate(split.X_test, split.y_test)["accuracy"], eval_map["accuracy"], 1e-12));

    cout << "6. Error handling checks\n";
    bool threw_csv = false;
    try { Dataset::load_csv("does_not_exist_12345.csv"); } catch (const runtime_error&) { threw_csv = true; }
    CHECK(threw_csv);

    bool threw_model = false;
    try { NeuralNetwork::load("does_not_exist_12345.json"); } catch (const runtime_error&) { threw_model = true; }
    CHECK(threw_model);

    // Regression CSV check
    const string reg_csv_path = "tmp_member3_reg.csv";
    {
        ofstream f(reg_csv_path);
        f << "x1,x2,y\n1.0,2.0,3.5\n2.0,4.0,7.0\n3.0,6.0,10.5\n4.0,8.0,14.0\n";
    }
    Dataset reg_ds = Dataset::load_csv(reg_csv_path, false);
    CHECK(reg_ds.n_samples() == 4 && reg_ds.n_features() == 2 && reg_ds.n_outputs() == 1);

    remove(csv_path.c_str());
    remove(model_path.c_str());
    remove(reg_csv_path.c_str());

    cout << "7. Real Fetal Health CSV check (runs automatically if dataset is present)\n";
    vector<string> candidates = {
        "data/datasets/fetal_health.csv",
        "../data/datasets/fetal_health.csv",
        "../../data/datasets/fetal_health.csv"
    };
    string found_fetal;
    for (const string& c : candidates) {
        ifstream probe(c);
        if (probe.good()) { found_fetal = c; break; }
    }
    if (!found_fetal.empty()) {
        cout << "   Found dataset at: " << found_fetal << "\n";
        Dataset fetal = Dataset::load_csv(found_fetal, true, -1, ',', true, true);
        fetal.print_info();
        DatasetSplit fetal_split = fetal.split_and_scale(0.70, 0.15, ScalingMethod::ZSCORE, 42, true);
        fetal_split.print_summary();
        CHECK(fetal.n_samples() == 2113 && fetal.stats.dropped_duplicate_rows == 13);
        CHECK(fetal.n_features() == 21 && fetal.n_outputs() == 3);

        NetworkConfig fcfg;
        fcfg.layer_sizes = {fetal_split.n_features(), 32, 16, fetal_split.n_outputs()};
        fcfg.activations = {"relu", "relu", "softmax"};
        NeuralNetwork fnet(fcfg);
        auto fm = fnet.evaluate(fetal_split.X_test, fetal_split.y_test);
        CHECK(fm.count("accuracy") == 1 && fm.count("macro_f1") == 1);
    } else {
        cout << "   [info] data/datasets/fetal_health.csv not added yet; skipped live dataset check.\n";
    }

    cout << "\n" << (failures == 0 ? "All Member 3 checks passed." : to_string(failures) + " check(s) FAILED") << "\n";
    return failures == 0 ? 0 : 1;
}
