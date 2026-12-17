Stock Replenishment System

Lowe’s India Hackathon Project

A Python-based prototype exploring how computer vision and time-series forecasting can support smarter inventory monitoring and stock replenishment decisions.

1. Problem Statement

Stock replenishment is an important part of supply-chain management. Retailers need to maintain sufficient inventory to meet customer demand while avoiding overstocking and unnecessary inventory costs.

Traditional inventory management often relies on manual stock counting and historical sales analysis. These processes can be time-consuming and may not respond quickly to changes in demand.

The objective of this project was to explore an intelligent stock replenishment approach using:

* Computer Vision: Estimate the number of products available in inventory from images.
* Time-Series Forecasting: Predict future product demand using historical sales data.
* Reorder Decision Support: Combine inventory levels and demand estimates to help determine when and how much stock may need replenishment.

2. Proposed Solution

The solution is divided into two major components.

A. Inventory Estimation Using Computer Vision

The first component explores automated inventory estimation using image processing.

Instead of manually counting products, the system processes an image of the inventory and estimates the number of visible objects.

The implemented image-processing pipeline uses OpenCV techniques:

1. Convert the input image into grayscale.
2. Apply image enhancement and contrast adjustment.
3. Perform threshold-based image segmentation.
4. Apply morphological operations such as erosion and dilation.
5. Identify connected components to estimate the number of objects.

The estimated object count can serve as an input to an inventory monitoring system.

Note: The implemented prototype uses classical image-processing techniques. A deep-learning-based object detection model or live camera integration could be considered for a more advanced implementation.

B. Product Demand Forecasting Using LSTM

The second component focuses on forecasting product demand from historical sales data.

Historical sales patterns can help estimate future demand and support replenishment planning.

The project uses a Long Short-Term Memory (LSTM) neural network, which is suitable for learning sequential patterns in time-series data.

Implementation workflow:

1. Load historical sales data using Pandas.
2. Process and analyse shop-level and product-level sales records.
3. Aggregate daily sales into monthly demand values.
4. Prepare sequential input data for model training.
5. Train an LSTM model using historical sales sequences.
6. Generate monthly demand predictions.

The model uses historical sales information to learn demand patterns over time.

3. System Architecture

The prototype follows two independent processing pipelines that contribute to the overall replenishment decision.

flowchart TD
    A[Stock Replenishment System] --> B[Inventory Estimation]
    A --> C[Demand Forecasting]
    B --> D[Product Image]
    D --> E[OpenCV Preprocessing]
    E --> F[Image Segmentation]
    F --> G[Morphological Operations]
    G --> H[Connected Component Analysis]
    H --> I[Estimated Inventory Count]
    C --> J[Historical Sales Dataset]
    J --> K[Data Processing with Pandas]
    K --> L[Monthly Sales Aggregation]
    L --> M[Sequence Preparation]
    M --> N[LSTM Model]
    N --> O[Predicted Product Demand]
    I --> P[Replenishment Decision Support]
    O --> P

Component Responsibilities

Component	Responsibility	Technology
Image preprocessing	Prepare inventory images	OpenCV
Image segmentation	Separate objects from the background	OpenCV
Object counting	Estimate visible inventory quantity	Connected Components
Sales processing	Clean and aggregate historical sales	Pandas, NumPy
Demand forecasting	Learn sequential sales patterns	Keras, LSTM
Model analysis	Evaluate and visualise data	Matplotlib, Seaborn

4. Dataset

The forecasting component uses historical retail sales data containing information about shops, products, categories and sales transactions.

Dataset	Description
sales_train.csv	Daily historical sales data from January 2013 to October 2015
test.csv	Test records for November 2015
items.csv	Product-level information
item_categories.csv	Product category information
shops.csv	Shop-level information
sample_submission.csv	Expected prediction output format

Important fields include:

* shop_id: Unique identifier of a shop.
* item_id: Unique identifier of a product.
* item_cnt_day: Number of products sold during a day.
* item_price: Product price.
* date: Transaction date.
* date_block_num: Consecutive month identifier.

5. Technology Stack

* Programming Language: Python
* Data Processing: Pandas, NumPy
* Computer Vision: OpenCV
* Machine Learning / Deep Learning: Keras, TensorFlow, LSTM
* Data Visualisation: Matplotlib, Seaborn, Plotly
* Development Environment: Jupyter Notebook

6. Design Considerations

The project explores two complementary sources of information:

Inventory availability: Image processing provides an estimate of the current visible stock.

Expected demand: Time-series forecasting estimates future product demand using historical sales patterns.

Combining these outputs provides a foundation for a replenishment decision-support workflow. In a production implementation, this could be extended with configurable reorder thresholds, supplier lead times, safety-stock calculations and purchase-order integration.

7. Current Scope and Future Enhancements

The current implementation is a proof of concept developed as part of the Lowe’s India Hackathon.

Potential enhancements include:

* Integrating a live camera feed for continuous inventory monitoring.
* Replacing classical image segmentation with a trained object-detection model.
* Incorporating seasonal and festival-related features into demand forecasting.
* Evaluating additional forecasting approaches such as ARIMA, XGBoost and Prophet.
* Introducing configurable reorder points and safety-stock calculations.
* Integrating inventory databases and automated purchase-order workflows.
* Deploying the solution as a scalable application with APIs and a dashboard.

8. Project Objective

The primary objective was to explore how computer vision and machine learning could reduce manual effort in inventory monitoring and improve demand-based stock replenishment decisions.