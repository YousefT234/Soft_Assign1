// Checks for Member 2's part: losses, backpropagation, fit().
// Build target: test_member2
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
static Matrix M(const vector<vector<double>>& rows) { return Matrix(rows); }
static mt19937 rng(0);

static Matrix randn(int r, int c) {
    normal_distribution<double> nd(0, 1);
    Matrix A(r, c);
    for (double& x : A.data) x = nd(rng);
    return A;
}

static Matrix one_hot(const vector<int>& labels, int k) {
    Matrix Y((int)labels.size(), k, 0.0);
    for (size_t i = 0; i < labels.size(); i++) Y((int)i, labels[i]) = 1.0;
    return Y;
}

static NetworkConfig make_cfg(vector<int> sizes, vector<string> acts, string loss, double lr = 0.01,
                              int epochs = 100, int batch = 32) {
    NetworkConfig c;
    c.layer_sizes = sizes;
    c.activations = acts;
    c.loss = loss;
    c.learning_rate = lr;
    c.epochs = epochs;
    c.batch_size = batch;
    return c;
}

// Compare backprop's dW/db with (L(w+h) - L(w-h)) / 2h for every parameter
static double gradient_check(NeuralNetwork& net, const Matrix& X, const Matrix& Y) {
    net.forward(X);
    net.backward(Y);
    double worst = 0, h = 1e-5;
    for (auto& layer : net.layers)
        for (auto [P, G] : {pair<Matrix*, Matrix>{&layer.W, layer.dW}, {&layer.b, layer.db}})
            for (size_t k = 0; k < P->data.size(); k++) {
                double old = P->data[k];
                P->data[k] = old + h;
                double up = net.compute_loss(X, Y);
                P->data[k] = old - h;
                double down = net.compute_loss(X, Y);
                P->data[k] = old;
                double num = (up - down) / (2 * h);
                worst = max(worst, fabs(num - G.data[k]) / max(1e-8, fabs(num) + fabs(G.data[k])));
            }
    return worst;
}

static bool throws(function<void()> f) {
    try { f(); } catch (const invalid_argument&) { return true; }
    return false;
}

int main() {
    cout << "1. Losses\n";
    CHECK(near(MSELoss().compute(M({{1, 2}}), M({{0, 0}})), 2.5));
    Matrix g = MSELoss().gradient(M({{1, 2}}), M({{0, 0}}));
    CHECK(near(g(0, 0), 1) && near(g(0, 1), 2));
    CHECK(near(CrossEntropyLoss().compute(M({{0.7, 0.2, 0.1}}), M({{1, 0, 0}})), -log(0.7)));
    CHECK(near(CrossEntropyLoss(true).compute(M({{0.8}, {0.3}}), M({{1}, {0}})), -(log(0.8) + log(0.7)) / 2));
    CHECK(isfinite(CrossEntropyLoss().compute(M({{0, 1}}), M({{1, 0}}))));

    cout << "2. One layer by hand\n";
    DenseLayer layer(2, 1, "linear", "random", rng);
    layer.W = M({{1}, {2}});
    layer.forward(M({{1, 1}, {2, 0}}));
    Matrix dX = layer.backward(M({{1}, {1}}));
    CHECK(near(layer.dW(0, 0), 3) && near(layer.dW(1, 0), 1));
    CHECK(near(layer.db(0, 0), 2));
    CHECK(near(dX(0, 0), 1) && near(dX(1, 1), 2));
    layer.update(0.1);
    CHECK(near(layer.W(0, 0), 0.7) && near(layer.b(0, 0), -0.2));

    cout << "3. Gradient check\n";
    {
        NeuralNetwork a(make_cfg({3, 5, 4, 2}, {"tanh", "sigmoid", "linear"}, "mse"));
        NeuralNetwork b(make_cfg({4, 6, 3}, {"relu", "softmax"}, "cross_entropy"));
        NeuralNetwork c(make_cfg({3, 4, 1}, {"tanh", "sigmoid"}, "cross_entropy"));
        double ea = gradient_check(a, randn(6, 3), randn(6, 2));
        double eb = gradient_check(b, randn(8, 4), one_hot({0, 1, 2, 0, 1, 2, 2, 1}, 3));
        double ec = gradient_check(c, randn(5, 3), M({{1}, {0}, {0}, {1}, {1}}));
        cout << "   max relative errors: " << ea << " " << eb << " " << ec << "\n";
        CHECK(ea < 1e-6 && eb < 1e-6 && ec < 1e-6);
    }

    cout << "4. XOR\n";
    {
        NeuralNetwork net(make_cfg({2, 4, 1}, {"tanh", "sigmoid"}, "cross_entropy", 0.5, 2000, 4));
        Matrix X = M({{0, 0}, {0, 1}, {1, 0}, {1, 1}}), Y = M({{0}, {1}, {1}, {0}});
        auto hist = net.fit(X, Y);
        Matrix out = net.forward(X);
        CHECK(hist.size() == 2000 && hist.back() < 0.05);
        CHECK(out(0, 0) < 0.5 && out(1, 0) > 0.5 && out(2, 0) > 0.5 && out(3, 0) < 0.5);
    }

    cout << "5. Three blobs, softmax\n";
    {
        double cx[] = {0, 4, 2}, cy[] = {0, 0, 3.5};
        normal_distribution<double> nd(0, 0.7);
        Matrix X(150, 2);
        vector<int> labels;
        for (int i = 0; i < 150; i++) {
            X(i, 0) = cx[i % 3] + nd(rng);
            X(i, 1) = cy[i % 3] + nd(rng);
            labels.push_back(i % 3);
        }
        NeuralNetwork net(make_cfg({2, 8, 3}, {"relu", "softmax"}, "cross_entropy", 0.1, 100, 16));
        net.print_every = 25;
        auto hist = net.fit(X, one_hot(labels, 3));
        Matrix out = net.forward(X);
        int correct = 0;
        for (int i = 0; i < 150; i++) {
            int best = max_element(out.data.begin() + i * 3, out.data.begin() + i * 3 + 3) - (out.data.begin() + i * 3);
            correct += best == labels[i];
        }
        cout << "   accuracy " << correct << "/150\n";
        CHECK(hist.back() < hist.front() / 4);
        CHECK(correct >= 140);
    }

    cout << "6. Regression y = sin(x)\n";
    {
        Matrix X(60, 1), Y(60, 1);
        for (int i = 0; i < 60; i++) X(i, 0) = -3 + 6.0 * i / 59, Y(i, 0) = sin(X(i, 0));
        NeuralNetwork net(make_cfg({1, 16, 1}, {"tanh", "linear"}, "mse", 0.05, 1500, 10));
        auto hist = net.fit(X, Y);
        cout << "   mse " << hist.front() << " -> " << hist.back() << "\n";
        CHECK(hist.back() < 0.01);
    }

    cout << "7. Same seed, same run\n";
    {
        NetworkConfig c = make_cfg({3, 5, 2}, {"sigmoid", "softmax"}, "cross_entropy", 0.01, 20, 4);
        Matrix X = randn(12, 3), Y = one_hot({0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0}, 2);
        NeuralNetwork a(c), b(c);
        CHECK(a.fit(X, Y) == b.fit(X, Y));
    }

    cout << "8. Bad input\n";
    {
        NeuralNetwork net(make_cfg({4, 8, 3}, {"relu", "softmax"}, "cross_entropy"));
        CHECK(throws([&] { net.fit(Matrix(5, 4), Matrix(4, 3)); }));
        CHECK(throws([&] { net.fit(Matrix(5, 2), Matrix(5, 3)); }));
        CHECK(throws([&] { net.fit(Matrix(5, 4), Matrix(5, 2)); }));
        NeuralNetwork softmax_mse(make_cfg({4, 3}, {"softmax"}, "mse"));
        CHECK(throws([&] { softmax_mse.fit(Matrix(5, 4), Matrix(5, 3)); }));
        NeuralNetwork linear_ce(make_cfg({4, 3}, {"linear"}, "cross_entropy"));
        CHECK(throws([&] { linear_ce.fit(Matrix(5, 4), Matrix(5, 3)); }));
    }

    cout << "9. Learning rate too high\n";
    {
        Matrix X(20, 1), Y(20, 1);
        for (int i = 0; i < 20; i++) X(i, 0) = 10 + i, Y(i, 0) = 100 * X(i, 0);
        NeuralNetwork net(make_cfg({1, 1}, {"linear"}, "mse", 5.0, 500));
        auto hist = net.fit(X, Y);
        CHECK(net.diverged && hist.size() < 500);
    }

    cout << (failures == 0 ? "\nAll Member 2 checks passed.\n" : "\n" + to_string(failures) + " check(s) FAILED\n");
    return failures == 0 ? 0 : 1;
}
