// Sales Revenue Forecaster - Trend + Seasonal-Index Regression (C++)
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <string>
#include <cstdlib>
#include <algorithm>
using namespace std;

const char* MON[] = {"Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"};
struct Rec { int m; string region, cat; double sales; };
struct Model { double a, b, sigma; vector<double> si; };

string num(int x) { ostringstream o; o << x; return o.str(); }
string label(int idx, int y0) { return string(MON[idx % 12]) + " " + num(y0 + idx / 12); }

void linreg(const vector<double>& y, double& a, double& b) {   // y = a + b*t
    double n = y.size(), st = 0, sy = 0, stt = 0, sty = 0;
    for (int i = 0; i < n; i++) { st += i; sy += y[i]; stt += (double)i * i; sty += i * y[i]; }
    b = (n * sty - st * sy) / (n * stt - st * st);
    a = (sy - b * st) / n;
}

double predict(const Model& M, int i) { return (M.a + M.b * i) * M.si[i % 12]; }

Model fit(const vector<double>& y) {
    Model M; int n = y.size(); double a, b;
    linreg(y, a, b);                                   // step 1: rough trend
    vector<double> sum(12, 0), cnt(12, 0);
    for (int i = 0; i < n; i++) { sum[i % 12] += y[i] / (a + b * i); cnt[i % 12]++; }
    M.si.resize(12); double avg = 0;
    for (int m = 0; m < 12; m++) { M.si[m] = sum[m] / cnt[m]; avg += M.si[m] / 12; }
    for (int m = 0; m < 12; m++) M.si[m] /= avg;       // step 2: seasonal index
    vector<double> d(n);
    for (int i = 0; i < n; i++) d[i] = y[i] / M.si[i % 12];
    linreg(d, M.a, M.b);                               // step 3: trend on de-seasonalised data
    double sse = 0;
    for (int i = 0; i < n; i++) { double e = y[i] - predict(M, i); sse += e * e; }
    M.sigma = sqrt(sse / (n - 2));                     // step 4: residual std. deviation
    return M;
}

vector<string> split(const string& line) {            // CSV split that respects "quoted, fields"
    vector<string> v; string f; bool q = false;
    for (size_t i = 0; i < line.size(); i++) {
        char ch = line[i];
        if (ch == '"') q = !q;
        else if (ch == ',' && !q) { v.push_back(f); f = ""; }
        else if (ch != '\r') f += ch;
    }
    v.push_back(f); return v;
}

vector<Rec> load(const string& path) {                 // works with the original Kaggle Superstore file
    vector<Rec> v; ifstream f(path.c_str()); string line; int c[4] = {-1, -1, -1, -1};
    if (!getline(f, line)) return v;
    vector<string> h = split(line);
    const char* names[4] = {"Order Date", "Region", "Category", "Sales"};
    for (int i = 0; i < (int)h.size(); i++)
        for (int k = 0; k < 4; k++) if (h[i].find(names[k]) != string::npos) c[k] = i;
    if (c[0] < 0 || c[1] < 0 || c[2] < 0 || c[3] < 0) return v;
    int need = max(max(c[0], c[1]), max(c[2], c[3]));
    vector<vector<string> > rows; bool dayFirst = false;
    while (getline(f, line)) {
        vector<string> r = split(line);
        if ((int)r.size() <= need) continue;
        size_t s1 = r[c[0]].find('/');
        if (s1 != string::npos && atoi(r[c[0]].substr(0, s1).c_str()) > 12) dayFirst = true;  // dd/mm/yyyy
        rows.push_back(r);
    }
    for (size_t i = 0; i < rows.size(); i++) {
        string d = rows[i][c[0]]; int y, m; size_t a = d.find('/'), b = d.rfind('/');
        if (a == string::npos) { y = atoi(d.substr(0, 4).c_str()); m = atoi(d.substr(5, 2).c_str()); }
        else { int p = atoi(d.substr(0, a).c_str()), q = atoi(d.substr(a + 1, b - a - 1).c_str());
               m = dayFirst ? q : p; y = atoi(d.substr(b + 1, 4).c_str()); }   // dd/mm or mm/dd
        Rec r; r.m = y * 12 + m - 1; r.region = rows[i][c[1]]; r.cat = rows[i][c[2]];
        r.sales = atof(rows[i][c[3]].c_str()); v.push_back(r);
    }
    return v;
}

vector<double> series(const vector<Rec>& R, int base, int len, const string& key) {
    vector<double> s(len, 0);
    for (size_t i = 0; i < R.size(); i++)
        if (key.empty() || R[i].region == key || R[i].cat == key) s[R[i].m - base] += R[i].sales;
    return s;
}

void group(const vector<Rec>& R, int base, int len, const vector<string>& keys, const string& title, int H) {
    cout << "\n " << title << "\n " << string(66, '-') << "\n"
         << " " << left << setw(18) << "Name" << right << setw(16) << "Same 6M Last Yr"
         << setw(16) << "Next 6M Fcst" << setw(12) << "YoY Growth" << "\n";
    for (size_t k = 0; k < keys.size(); k++) {
        vector<double> s = series(R, base, len, keys[k]); Model M = fit(s);
        double act = 0, fc = 0;
        for (int i = len - 12; i < len - 12 + H; i++) act += s[i];
        for (int i = len; i < len + H; i++) fc += predict(M, i);
        cout << " " << left << setw(18) << keys[k] << right << setw(16) << fixed << setprecision(0) << act
             << setw(16) << fc << setw(11) << setprecision(1) << (fc / act - 1) * 100 << "%\n";
    }
}

int main(int argc, char** argv) {
    string path = argc > 1 ? argv[1] : "sales_data.csv";
    vector<Rec> R = load(path);
    if (R.empty()) { cout << "Could not read " << path << " (keep it in the same folder as the program;"
                          << " needs Order Date, Region, Category, Sales)\n"; cin.get(); return 1; }
    int lo = R[0].m, hi = R[0].m;
    for (size_t i = 0; i < R.size(); i++) { lo = min(lo, R[i].m); hi = max(hi, R[i].m); }
    int y0 = lo / 12, base = y0 * 12, N = hi - base + 1, H = 6;
    if (N < 24) { cout << "Need at least 24 months of data.\n"; cin.get(); return 1; }
    vector<double> y = series(R, base, N, "");

    cout << "\n ======================================================================\n"
         << "            SALES REVENUE FORECASTER  (Trend + Seasonal Regression)\n"
         << " ======================================================================\n"
         << " Records loaded : " << R.size() << "\n Period         : " << label(0, y0)
         << " to " << label(N - 1, y0) << " (" << N << " months)\n";

    // ---- Back-testing: train on first N-6 months, test on last 6 ----
    vector<double> tr(y.begin(), y.end() - H); Model T = fit(tr);
    double mae = 0, mse = 0, mape = 0;
    cout << "\n BACK-TEST (model trained up to " << label(N - H - 1, y0) << ")\n " << string(66, '-') << "\n"
         << " " << left << setw(12) << "Month" << right << setw(14) << "Actual" << setw(14)
         << "Predicted" << setw(14) << "Error" << setw(10) << "APE %" << "\n";
    for (int i = N - H; i < N; i++) {
        double p = predict(T, i), e = y[i] - p, ape = fabs(e) / y[i] * 100;
        mae += fabs(e) / H; mse += e * e / H; mape += ape / H;
        cout << " " << left << setw(12) << label(i, y0) << right << fixed << setprecision(0) << setw(14) << y[i]
             << setw(14) << p << setw(14) << e << setw(10) << setprecision(2) << ape << "\n";
    }
    cout << " MAE = " << setprecision(0) << mae << " | RMSE = " << sqrt(mse) << " | MAPE = "
         << setprecision(2) << mape << "% | Accuracy = " << 100 - mape << "%\n";

    // ---- Final model on all data and forecast ----
    Model M = fit(y);
    cout << "\n FINAL MODEL: Trend = " << setprecision(0) << M.a << " + " << setprecision(1) << M.b
         << " x t   (growth about " << setprecision(2) << M.b / y[N - 1] * 100 << "% of monthly sales per month)\n"
         << " Seasonal index: ";
    for (int m = 0; m < 12; m++) cout << MON[m] << "=" << setprecision(2) << M.si[m] << (m < 11 ? " " : "\n");
    cout << "\n FORECAST - NEXT " << H << " MONTHS (95% range)\n " << string(66, '-') << "\n"
         << " " << left << setw(12) << "Month" << right << setw(12) << "Forecast" << setw(12) << "Low"
         << setw(12) << "High" << "  Chart\n";
    for (int i = N; i < N + H; i++) {
        double p = predict(M, i), w = 1.96 * M.sigma;
        cout << " " << left << setw(12) << label(i, y0) << right << fixed << setprecision(0) << setw(12) << p
             << setw(12) << p - w << setw(12) << p + w << "  " << string((int)(p / 4000), '#') << "\n";
    }
    string rg[] = {"West", "East", "Central", "South"}, ct[] = {"Furniture", "Office Supplies", "Technology"};
    vector<string> regions(rg, rg + 4), cats(ct, ct + 3);
    group(R, base, N, regions, "REGION-WISE OUTLOOK", H);
    group(R, base, N, cats, "CATEGORY-WISE OUTLOOK", H);
    cout << "\n Press Enter to exit...";
    cin.get();
    return 0;
}
