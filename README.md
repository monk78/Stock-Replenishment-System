# Stock Replenishment System

> A Lowe's India Hackathon prototype that uses **computer vision** to count the stock on hand and an **LSTM network** to forecast demand, which together give the two inputs a reorder decision needs.

![Python](https://img.shields.io/badge/Python-3.7-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-image%20processing-green)
![Keras](https://img.shields.io/badge/Keras-LSTM-red)
![Status](https://img.shields.io/badge/status-proof%20of%20concept-lightgrey)

---

## Table of contents

- [The problem](#the-problem)
- [How it works](#how-it-works)
  - [Part 1: Counting stock from an image](#part-1-counting-stock-from-an-image)
  - [Part 2: Forecasting demand with an LSTM](#part-2-forecasting-demand-with-an-lstm)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Datasets](#datasets)
- [Getting started](#getting-started)
- [Limitations and next steps](#limitations-and-next-steps)
- [Authors](#authors)

---

## The problem

Stock replenishment means ordering more stock so that a shop can meet customer demand. If a shop orders too little, it runs out of stock. If it orders too much, money sits on the shelves. Doing this by hand means counting stock and reading sales history, which is slow and reacts late when demand changes.

A replenishment system has to answer two questions:

| Question | What this project uses |
|---|---|
| **When should we reorder?** We need to know how much stock is on hand and whether it has fallen below a reorder point. | Count products automatically from a photo instead of by hand. |
| **How much should we reorder?** We need to know how much will sell before the next delivery. | Forecast each product's monthly sales from its sales history. |

## How it works

```mermaid
flowchart LR
    subgraph P1[Part 1: Stock on hand]
        A[Shelf / stock image] --> B[Grayscale + gamma correction]
        B --> C[Adaptive threshold]
        C --> D[Dilation + erosion + median blur]
        D --> E[Connected components]
        E --> F[Item count]
    end
    subgraph P2[Part 2: Expected demand]
        G[Daily sales history] --> H[Monthly totals per shop and item]
        H --> I[12-month sliding windows]
        I --> J[Stacked LSTM]
        J --> K[Next-month sales forecast]
    end
    F --> R{Reorder decision}
    K --> R
```

### Part 1: Counting stock from an image

This part uses classical image processing in OpenCV, with no trained model. These are the steps for each image:

1. **Pre-processing.** The image is converted to grayscale and its contrast is adjusted with gamma correction (γ = 1.2), so that small objects stand out from a background of similar brightness.
2. **Segmentation.** A local adaptive Gaussian threshold (block size 255, C = 19) separates objects from the background, and the result is inverted.
3. **Post-processing.** Dilation followed by erosion (a 15×15 kernel, which is a morphological closing) joins fragments that belong to the same object. A 7×7 median blur removes the remaining noise.
4. **Counting.** `cv2.connectedComponents` labels each separate region. The number of objects is the number of labels minus one, since one label is the background.

On the sample image (`obj.jpg`) the pipeline counts **9 objects**.

There is a longer write-up of the reasoning in [`Full Explanation/object counting.txt`](Full%20Explanation/object%20counting.txt).

### Part 2: Forecasting demand with an LSTM

1. **Load and join** the sales, items, shops and categories tables with Pandas.
2. **Explore** monthly sales per shop and daily sales per item. Peaks that appear in every shop at the same time point to holidays and festivals. Differences between shops reflect their location and customers.
3. **Filter** the data to the shops and items that appear in the test set.
4. **Aggregate** daily sales into monthly totals for each `(shop_id, item_id)` pair. Months with totals outside the range 0 to 20 are dropped as outliers.
5. **Build sequences.** Months 20 to 33 are pivoted into a series for each shop and item. Each training sample is 12 consecutive months, and its label is the month that follows. This gives 222,586 samples, split 90/10 into training and validation sets.
6. **Train** a small stacked LSTM:

   | Layer | Output | Parameters |
   |---|---|---|
   | LSTM(10), returns sequences | 12 × 10 | 480 |
   | LSTM(6, relu), returns sequences | 12 × 6 | 408 |
   | LSTM(1, relu) | 1 | 32 |
   | Dense(10, relu) | 10 | 20 |
   | Dense(10, relu) | 10 | 110 |
   | Dense(1) | 1 | 11 |
   | **Total** | | **1,061** |

   The model uses MSE loss with the Adam optimizer (learning rate 1e-4), and was trained for 15 epochs with a batch size of 64.

7. **Predict** November 2015 sales for all 214,200 shop and item pairs, using the last 12 months of history for each. The predictions are clipped to the range 0 to 20 and written to `lstm_submission.csv`.

## Results

| Metric | Value |
|---|---|
| Training MSE (epoch 15) | 1.167 |
| Validation MSE (epoch 15) | 1.145 (best 1.141, at epoch 14) |
| Validation RMSE | ≈ 1.07 items per month |
| Objects counted in `obj.jpg` | 9 |

`lstm_submission.csv` contains the forecast number of units each shop will sell of each item in November 2015. You can compare this with the stock count from Part 1 to decide how much to reorder.

## Repository structure

```
Stock-Replenishment-System/
├── Source Code/
│   └── smartStore.ipynb          # Main notebook: object counting + EDA + LSTM forecast
├── Full Explanation/
│   └── object counting.txt       # Write-up of the segmentation approach
├── data used in algorithm/
│   ├── obj.jpg                   # Sample image for object counting
│   ├── sales_train.csv           # Daily sales, Jan 2013 – Oct 2015 (~95 MB)
│   ├── items.csv                 # Item names and categories
│   ├── item_categories.csv       # Category names
│   ├── shops.csv                 # Shop names
│   ├── test.csv                  # Shop and item pairs to forecast for Nov 2015
│   ├── sample_submission.csv     # Example output format
│   ├── train.csv                 # Second dataset (10 stores × 50 items, 2013–2017), used for daily trend plots
│   └── lstm_submission.csv       # Model output: forecast monthly sales per (shop, item)
└── README.md
```

## Datasets

**Main forecasting dataset** (`sales_train.csv` and related files): about 2.9 million daily sales records across **60 shops** and **21,807 items**, from January 2013 to October 2015. The shop and item names are in Russian because the data comes from a Russian retailer. These are its most important fields:

| Field | Meaning |
|---|---|
| `date` | Date of the sale (dd.mm.yyyy) |
| `date_block_num` | Month number: January 2013 is 0, and October 2015 is 33 |
| `shop_id` | Shop identifier |
| `item_id` | Item identifier |
| `item_price` | Price of the item |
| `item_cnt_day` | Units sold that day. Returns are negative. |

**Secondary dataset** (`train.csv`): daily sales for 10 stores and 50 items from 2013 to 2017. It is used only to plot daily trends for each item and find holiday spikes.

## Getting started

### Requirements

- Python 3.7. The notebook was written with standalone Keras on TensorFlow 1.x/2.0.
- The packages below:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn opencv-contrib-python \
            "tensorflow<2.4" keras plotly cufflinks python-dateutil
```

### Run

```bash
git clone https://github.com/monk78/Stock-Replenishment-System.git
cd Stock-Replenishment-System

jupyter notebook "Source Code/smartStore.ipynb"
```

The notebook reads its data from `../data used in algorithm/`, so open it from the `Source Code` folder as shown above. The forecast is written back to the same data folder as `lstm_submission.csv`.

Run the cells from top to bottom. Part 1 runs in seconds. Training the LSTM takes about 8 minutes on a CPU (around 30 seconds per epoch).

> **Note on newer library versions:** the imports `keras.utils.vis_utils` and `optimizers.Adam(lr)` come from older Keras. If you use TensorFlow 2.x with `tf.keras`, change them to `from tensorflow import keras` and `keras.optimizers.Adam(learning_rate=1e-4)`.

## Limitations and next steps

This is a hackathon proof of concept, so some parts are deliberately simple:

- **No reorder logic yet.** The stock count and the demand forecast are produced separately. They are not yet combined into a reorder point, safety stock or order quantity.
- **Classical vision only.** Threshold-based counting works on clean, well-separated objects. Overlapping products or cluttered shelves need a trained object detector, such as the TensorFlow Object Detection API or YOLO.
- **One feature only.** The LSTM sees past monthly sales and nothing else. Price, category, shop and holiday or festival calendars are not used yet.
- **Outliers removed.** Months with more than 20 units are dropped before training, so the model under-forecasts fast-selling items.
- **Next steps:**
  - Add a live camera feed for continuous counting.
  - Combine both outputs into a reorder-point formula that accounts for supplier lead time.
  - Compare the LSTM with ARIMA, Prophet and XGBoost.
  - Expose the system through an API and a dashboard.

## Authors

- **Varun Pandey**, NIT Srinagar
- **Abhay Singh Rajput**, NIT Srinagar

Built for the **Lowe's India Hackathon**.
