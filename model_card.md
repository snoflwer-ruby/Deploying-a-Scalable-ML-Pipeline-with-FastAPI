# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details
Sheryl created this model as part of the Machine Learning DevOps course at Western Governors University. The model uses a Random Forest Classifier from scikit-learn with a random state of 42 and all other hyperparameters set to their default values.

## Intended Use
This model is intended to predict whether an individual's annual income is above $50,000 or $50,000 and below based on demographic and employment characteristics. The intended users are data analysts and researchers interested in understanding income classification patterns.

## Training Data
The model was trained using 80% of the data from the provided census.csv dataset. The dataset contains demographic, educational, and employment information. A One-Hot Encoder was used to process the categorical features, and a Label Binarizer was used to convert the salary labels into numerical values for training the model.

## Evaluation Data
The remaining 20% of the census.csv dataset was used to evaluate the model. This data was not used during model training. The evaluation data was processed using the same encoder and label binarizer created during training. Model performance was also evaluated across individual categories within each categorical feature.

## Metrics
_Please include the metrics used and your model's performance on those metrics._
The model was evaluated using precision, recall, and F1 score. The overall precision was 0.7351, recall was 0.6211, and F1 score was 0.6733.

Performance varied across categorical slices. For example, within the workclass feature, the Self-emp-inc category had an F1 score of 0.8120, while the Private category had an F1 score of 0.6659. The performance results for all categorical slices are available in the slice_output.txt file.

## Ethical Considerations
The census dataset includes sensitive demographic features such as race, sex, and age, which may introduce bias into the model's predictions. Historical income inequalities may also be reflected in the training data. Although performance was evaluated across categorical slices, this does not guarantee fairness. The model should not be used to make decisions regarding employment, lending, or other financial opportunities for individuals.

## Caveats and Recommendations
The model's performance varies across categorical groups, and categories with limited data may produce less reliable predictions. The model may not accurately represent current income trends or populations outside the training dataset. It is recommended to use more recent and diverse data, explore hyperparameter tuning, and continue evaluating model performance across demographic groups.
