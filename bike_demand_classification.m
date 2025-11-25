%% 1. INITIALIZATION AND DATA LOADING
rng(12345, 'twister'); 

T = readtable('Bike Sharing Demand.csv'); 


median_cnt = median(T.cnt);
 
% if cnt > median = 1 (High Demand) else: 0 (Low Demand) 
T.Demand_Class = (T.cnt > median_cnt);

disp('Data loaded and classification target defined.');

%% 4. DATA CLEANING AND SPLITTING

response = T.Demand_Class; 

predictors = removevars(T, {'instant', 'dteday', 'casual', 'registered', 'cnt', 'Demand_Class'});

% Feature Scaling (Normalization)

predictors = normalize(predictors); 
disp('Predictor data scaled.');

%% 5. SPLIT DATA 

cv = cvpartition(response, 'HoldOut', 0.30);

trainData = predictors(training(cv), :);  
testData  = predictors(test(cv), :);     

trainResponse = double(response(training(cv))); 
testResponse = double(response(test(cv)));

fprintf('Train rows: %d, Test rows: %d\n', height(trainData), height(testData));

%% 6. MODEL TRAINING AND COMPARISON

predictorNames = predictors.Properties.VariableNames; 

classNames = [0; 1];

% Model 1: Logistic Regression (Linear Baseline)
mdl_lr = fitclinear(trainData, trainResponse, 'Learner', 'logistic', 'Regularization', 'lasso', 'ClassNames', classNames);

% Model 2: K-Nearest Neighbors (Distance-Based)
mdl_knn = fitcknn(trainData, trainResponse, 'NumNeighbors', 5, 'ClassNames', classNames);

% Model 3: Random Forest (Ensemble/Tree-Based)
mdl_rf = fitcensemble(trainData, trainResponse, 'Method', 'Bag', 'NumLearningCycles', 50, 'ClassNames', classNames);

%% 7. MODEL PREDICTION 

testData_array = table2array(testData);

yPred_lr = predict(mdl_lr, testData_array);
yPred_knn = predict(mdl_knn, testData_array);
yPred_rf = predict(mdl_rf, testData_array);

%% 8. MODEL EVALUATION

acc_lr = sum(yPred_lr == testResponse) / length(testResponse);
acc_knn = sum(yPred_knn == testResponse) / length(testResponse);
acc_rf = sum(yPred_rf == testResponse) / length(testResponse);

fprintf('\n--- Final Model Comparison ---\n');
fprintf('Logistic Regression Accuracy: %.4f\n', acc_lr);
fprintf('K-Nearest Neighbors Accuracy: %.4f\n', acc_knn);
fprintf('Random Forest Accuracy:       %.4f\n', acc_rf);


%% 9. VISUALIZATION (CONFUSION MATRIX FOR BEST MODEL)

if acc_rf >= acc_lr && acc_rf >= acc_knn
    best_model_name = 'Random Forest';
    yPred_best = yPred_rf;
elseif acc_lr >= acc_knn
    best_model_name = 'Logistic Regression';
    yPred_best = yPred_lr;
else
    best_model_name = 'K-Nearest Neighbors';
    yPred_best = yPred_knn;
end

fprintf('\nConclusion: The Best Model is %s\n', best_model_name);

figure;
confusionchart(testResponse, yPred_best, 'Title', ['Confusion Matrix for ', best_model_name]);
title(['Confusion Matrix for ', best_model_name, ' (Accuracy: ', num2str(max([acc_lr, acc_knn, acc_rf])), ')']);