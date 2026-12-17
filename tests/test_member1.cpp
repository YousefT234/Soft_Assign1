// Checks for Member 1's part: Matrix, activations, config, forward pass.
// Build target: test_member1   (see CMakeLists.txt)
#include <bits/stdc++.h>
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
    cout << "1. Matrix\n";
    Matrix A({{1, 2, 3}, {4, 5, 6}});
    Matrix B({{1, 0}, {0, 1}, {1, 1}});
    Matrix C = A * B;  // {{4, 5}, {10, 11}}
    CHECK(C.rows == 2 && C.cols == 2);
    CHECK(C(0, 0) == 4 && C(0, 1) == 5 && C(1, 0) == 10 && C(1, 1) == 11);
    CHECK(A.transpose()(2, 1) == 6);
    Matrix bias({{10, 20, 30}});
    CHECK(A.add_row_vector(bias)(1, 2) == 36);

    cout << "2. Activations on z = [-2, 0, 3]\n";
    Matrix z({{-2, 0, 3}});
    Matrix relu = ReLU().forward(z);
    CHECK(relu(0, 0) == 0 && relu(0, 2) == 3);
    CHECK(near(Sigmoid().forward(z)(0, 1), 0.5));
    CHECK(near(Tanh().forward(z)(0, 1), 0.0));
    Matrix sm = Softmax().forward(z);
    CHECK(near(sm(0, 0) + sm(0, 1) + sm(0, 2), 1.0));
    CHECK(sm(0, 2) > sm(0, 1) && sm(0, 1) > sm(0, 0));
    Matrix big({{1000, 1001}});  // would overflow without the max trick
    CHECK(!isnan(Softmax().forward(big)(0, 0)));
    cout << "   softmax = "; sm.print(3);

    cout << "3. Classifier 4 -> 8 -> 6 -> 3\n";
    NetworkConfig cfg;
    cfg.layer_sizes = {4, 8, 6, 3};
    cfg.activations = {"relu", "tanh", "softmax"};
    cfg.loss = "cross_entropy";
    cfg.learning_rate = 0.05;
    cfg.epochs = 200;
    cfg.batch_size = 16;
    NeuralNetwork net(cfg);
    net.summary();
    CHECK(net.n_params() == (4 * 8 + 8) + (8 * 6 + 6) + (6 * 3 + 3));

    mt19937 rng(0);
    normal_distribution<double> nd(0, 1);
    Matrix X(5, 4);
    for (double& x : X.data) x = nd(rng);
    Matrix out = net.forward(X);
    CHECK(out.rows == 5 && out.cols == 3);
    bool rows_sum_to_one = true;
    for (int i = 0; i < out.rows; i++)
        rows_sum_to_one &= near(out(i, 0) + out(i, 1) + out(i, 2), 1.0);
    CHECK(rows_sum_to_one);
    cout << "   output for 5 samples:\n"; out.print(4);

    cout << "4. Same seed -> same output\n";
    NeuralNetwork net2(cfg);
    CHECK(net2.forward(X).data == out.data);

    cout << "5. Single sample\n";
    CHECK(net.forward(X.row(0)).rows == 1);

    cout << "6. Regression net 3 -> 5 -> 1 (linear output)\n";
    NetworkConfig rc;
    rc.layer_sizes = {3, 5, 1};
    rc.activations = {"sigmoid", "linear"};
    rc.loss = "mse";
    NeuralNetwork reg(rc);
    Matrix r = reg.forward(Matrix(2, 3, 1.0));
    CHECK(r.rows == 2 && r.cols == 1);

    cout << "7. Bad configs are rejected\n";
    vector<pair<vector<int>, vector<string>>> bad = {
        {{4, 3}, {"relu", "softmax"}},
        {{4, 8, 3}, {"softmax", "softmax"}},
        {{4, 8, 3}, {"relu", "swish"}},
    };
    for (auto& [sizes, acts] : bad) {
        NetworkConfig b;
        b.layer_sizes = sizes;
        b.activations = acts;
        try {
            NeuralNetwork n(b);
            cout << "  FAIL not rejected\n";
            failures++;
        } catch (const invalid_argument& e) {
            cout << "  ok   rejected: " << e.what() << "\n";
        }
    }
    try {
        net.forward(Matrix(1, 7));
        cout << "  FAIL wrong input size not rejected\n";
        failures++;
    } catch (const invalid_argument& e) {
        cout << "  ok   rejected: " << e.what() << "\n";
    }

    cout << "\n" << (failures == 0 ? "All Member 1 checks passed." : to_string(failures) + " check(s) FAILED") << "\n";
    return failures == 0 ? 0 : 1;
}
