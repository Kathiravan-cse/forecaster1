# Sales Revenue Forecaster

Mini Project (Topic 14) - Kalaignarkarunanidhi Institute of Technology
Kathiravan C | 711526BCS123 | CSE | Section E | I Year, I Semester | 2026-2027

Forecasts the next 6 months of sales revenue using **trend + seasonal-index regression**,
with **back-testing (MAE, RMSE, MAPE)**, a **95% confidence range** and
**region-wise / category-wise outlook**. Core project is written in **C++**
(standard library only). A browser prototype uses the same algorithm.

## Files
| File | Purpose |
|------|---------|
| `forecaster.cpp` | C++ console program (main project) |
| `sales_data.csv` | Sample data in Kaggle Superstore format. The original Kaggle file also works directly (`forecaster train.csv`) |
| `prototype.html` | Browser prototype (open in Chrome/Edge, supports CSV upload) |
| `Sales_Revenue_Forecaster_Mini_Project_Report.pdf` | Project report |

## Run (C++)
    g++ forecaster.cpp -o forecaster
    ./forecaster            # Windows: forecaster.exe
    ./forecaster mydata.csv # optional: use another file

## Run (prototype)
Open `prototype.html` in a browser.
