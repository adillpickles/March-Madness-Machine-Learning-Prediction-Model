# March Madness Prediction Model

This project was developed for an Algorithms and Probability course to predict NCAA March Madness outcomes using a Stacked Ensemble Machine Learning approach.

### Core Methodology
The model architecture uses a multi-layered approach to combine diverse statistical perspectives:

* **Stacked Ensemble (Meta-Model):** A Gradient Boosting Classifier acts as the final decision-maker, learning how to optimally weight predictions from several base models.
* **Base Models:** The system aggregates results from:
    * **Random Forest:** An ensemble of decision trees that averages predictions to avoid noise.
    * **Neural Network (MLP) & Logistic Regression:** Used for pattern recognition and calculating win probabilities based on weighted inputs.
    * **ELO System:** A dynamic rating system that updates based on team strength and momentum.
    * **Goto Conversion:** Transforms expert betting odds into mathematical probabilities, weighted to emphasize accuracy.



### Technical Highlights
* **Feature Engineering:** The model processes advanced stats including Offensive/Defensive Efficiency, Seed differences, and shooting percentages (FG, 3P, FT).
* **Recency Decay:** Implements Exponential Decay Weighting to prioritize recent season performance over older historical data.
* **Robust Validation:** Uses Year-by-Year Cross-Validation to simulate real-world conditions where only past data is available to predict future outcomes.
* **Interactive Interface:** A Streamlit dashboard provides a UI for single-game predictions, tournament simulations, and historical backtesting.
