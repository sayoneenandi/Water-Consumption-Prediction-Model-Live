# Water-Consumption-Prediction-Model-Live
This model analyses a water consumption data set and checks the accuracy of the model by running a dummy data generator that feeds it data whenever the system is refreshed or opened.

## Run it

```bash
pip install -r requirements.txt
streamlit run waterconsumptionstreamlit.py
```

The dashboard opens with `sample_data.csv` (a year of daily readings for five regions) so you can explore it straight away. To use your own data, upload a CSV in the sidebar with these columns:

| Column | Meaning |
| --- | --- |
| `date` | Reading date, e.g. `2024-01-31` |
| `region` | Region or area name |
| `consumption_liters` | Water consumed, in litres |

For live prediction, pick a region and date in the "Live Water Consumption Prediction" form.
