# STAT 386 Final Project Proposal

**Group Members:** Bryson Evans, Jackson Justice

## Data Sources

We will be using a detailed dataset from PFF that contains play-by-play information from the NFL. For example, it has columns such as down, distance, offense, defense, play outcome, drive outcome, score, etc., for a total of 42 columns. Bryson already obtained this for his data acquisition blog project. Then, we will need some measure of team strength from a source such as the public nflfastR package, which has built-in play by play NFL data for R, including the metric we need, "Expected Points Added".

## Research Questions

- How do decisions change with yards to gain, field position, score, quarter, and team?
- Which teams go for it more often in comparable situations?
- How do fourth-down conversion rates differ across situations?

## Data Cleaning, Analysis, and Visualization

We will need to join these data sources using PFF's unique team ID system and team acronyms, which won't be too complicated since there are only 32 teams and we can manually make the team ID key match for a join if needed. We will likely fit a tree-based model with a logistic regression output that accepts details about the situation of the looming fourth-down decision and returns a probability that the offense converts. This probability can be multiplied by the expected points added from such a play and then compared to the expectation for points added from a field goal or punt. We can add visualizations for certain parts of the field and visualizations for probabilities of different outcomes at each of these spots.

## Python Package Functions

We will develop a function in our python package that accepts a yard line or some sort of field identifier, and then draws a football field to plot the data on. We can also add a function that fits the 4th down conversion model so anyone else can input the details of their 4th down situation and have the probabilities of each outcome returned.

## Package Integration

This package will support our analysis by being the main mechanism behind our data science model and by helping visualizations fit in the context of football.

## Division of Responsibilities

- **Bryson:** lead data acquisition, cleaning pipeline, and package structure.
- **Jackson:** lead exploratory charts and Streamlit interface.
- **Both:** research decisions, modeling if feasible, validation, documentation, report, GitHub contributions.

Adjust based on preferences.

## Potential Challenges

We shouldn't have any significant challenges collecting the data, since we already have most of it. Package development is entirely new to us, so there will probably be challenges we have not considered yet. Analysis on football situations is difficult because it requires so many variables, so there could be challenges with finding the subtle signals among all this information. We may need to turn to XGBoost to get a really deep look at how the variables are related. These models tend to overfit, so we will need to hold out our data to do cross validation on different hyperparameter configurations.

## Project Feasibility

This project can be completed in six weeks because we have access to neat data by way of API, and we already have a lot of it. We can spend more time getting the modeling, package, and visualizations done right.