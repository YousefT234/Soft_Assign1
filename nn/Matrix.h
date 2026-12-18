#pragma once
#include <bits/stdc++.h>
using namespace std;

class Matrix {
public:
    int rows = 0, cols = 0;
    vector<double> data;

    Matrix() = default;
    Matrix(int r, int c, double value = 0.0) : rows(r), cols(c), data((size_t)r * c, value) {}

    Matrix(const vector<vector<double>>& v) {
        rows = (int)v.size();
        cols = rows ? (int)v[0].size() : 0;
        data.reserve((size_t)rows * cols);
        for (const auto& row : v) {
            if ((int)row.size() != cols) throw invalid_argument("Matrix: rows have different lengths");
            data.insert(data.end(), row.begin(), row.end());
        }
    }

    double& operator()(int r, int c) { return data[(size_t)r * cols + c]; }
    double operator()(int r, int c) const { return data[(size_t)r * cols + c]; }

    Matrix operator*(const Matrix& o) const {
        if (cols != o.rows)
            throw invalid_argument("Matrix *: shapes (" + to_string(rows) + "x" + to_string(cols) + ") and (" +
                                   to_string(o.rows) + "x" + to_string(o.cols) + ") do not match");
        Matrix res(rows, o.cols);
        for (int i = 0; i < rows; i++)
            for (int k = 0; k < cols; k++) {
                double a = (*this)(i, k);
                for (int j = 0; j < o.cols; j++) res(i, j) += a * o(k, j);
            }
        return res;
    }

    Matrix transpose() const {
        Matrix t(cols, rows);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) t(j, i) = (*this)(i, j);
        return t;
    }

    Matrix add_row_vector(const Matrix& b) const {
        if (b.rows != 1 || b.cols != cols) throw invalid_argument("add_row_vector: bias shape mismatch");
        Matrix res = *this;
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) res(i, j) += b(0, j);
        return res;
    }

    Matrix hadamard(const Matrix& o) const {
        if (rows != o.rows || cols != o.cols) throw invalid_argument("hadamard: shape mismatch");
        Matrix res = *this;
        for (size_t i = 0; i < data.size(); i++) res.data[i] *= o.data[i];
        return res;
    }

    Matrix apply(const function<double(double)>& f) const {
        Matrix res = *this;
        for (double& x : res.data) x = f(x);
        return res;
    }

    Matrix row(int i) const {
        Matrix r(1, cols);
        for (int j = 0; j < cols; j++) r(0, j) = (*this)(i, j);
        return r;
    }

    string shape() const { return "(" + to_string(rows) + "x" + to_string(cols) + ")"; }

    void print(int precision = 4) const {
        cout << fixed << setprecision(precision);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) cout << setw(precision + 4) << (*this)(i, j) << " ";
            cout << "\n";
        }
    }
};
