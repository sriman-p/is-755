Vehicle Position Estimation and Path Prediction with Missing Data

Midterm Project Progress Report
IS 755 Advanced Artificial Intelligence
Team Vision
Vamsi and Sriman

## 1 Significance of the topic

A vehicle can disappear from a tracking system for a short time. It may slow down or turn during that gap. Using only its last speed can give the wrong position. Nearby traffic and road lanes may help. Our project tests whether these clues improve the position estimate and the predicted path.

## 2 Problem and background

The project starts with a vehicle whose earlier movements are known. The model gets about two seconds of its past motion. It must estimate the missing positions and predict the path for the next three seconds after a fixed cutoff. The tests use gaps of 0, 0.5, 1, and 2 seconds.

The data come from the Waymo Open Motion Dataset [1]. Part of a known path is hidden on purpose. The true positions are kept to check the answers. Nearby road users can provide new information during the gap. The model can use only information available at each step. It cannot use later data to predict an earlier position. The gaps are created for the test, so they do not prove that a sensor lost sight of a vehicle.

## 3 Related work

Social Attention [2] learns how much nearby pedestrians matter when predicting motion. It gives us a reason to compare learned weights with distance weights. Scene Informer [3] uses attention to study hidden road users and predict paths. Wayformer [4] uses attention to combine motion and road information. These papers guide the project. Our code uses smaller models, and the target vehicle is already known.

## 4 Overall goals

- Build a working data preparation and testing process.

- Estimate vehicle positions during short gaps and predict the next path.

- Test whether nearby traffic helps and compare ways to use it.

- Use more data and compare more models for the final project.

## 5 Progress so far

The code can load the data, create gaps, train models, and save test errors. Small example files and made-up scenes were used to check the code first. The early results below use real Waymo data. This midterm report focuses on simple motion models and the first GRU tests.

## 6 Implementation details

### Data collection and preparation

The pilot uses four Waymo training files obtained through authorized access. Of 293 records checked, 292 were read successfully. One record had inconsistent time and track lengths and was left out. Up to two vehicles with complete motion data were selected per record. This gave 563 vehicles. Four gap settings per vehicle produced 2,252 examples.

There are 413 vehicles for training, 74 for validation, and 76 for testing. These give 1,652, 296, and 304 examples. All versions from one source record stay in the same group. Validation data help choose the saved model. Test data measure its errors.

Each example keeps 21 recorded time steps over about two seconds. Hidden values are set to zero and marked as missing. Positions are measured from the vehicle's last known position and direction. The inputs include up to eight nearby road users within 50 meters and 32 road lane points. The code checks which nearby observations are available at each step.

### Methods and training

Constant velocity continues the last speed and direction. Constant acceleration uses the recent change in motion. The learned models use a gated recurrent unit, or GRU, to keep information from earlier steps. Three versions give nearby road users equal weights, distance weights, or learned weights. A weight controls how much a road user's information is used.

Each of these three GRU versions was trained three times with different random starting values. Each run used batches of 64 examples and up to 12 passes through the training data. Validation results were used to choose the saved model.

## 7 Early results

The table shows results for a one second gap. The first error is measured at the end of the gap. The second is the average error over the next three seconds. All values are in meters. Lower values are better.

| Method | Error after gap | Average future error |
| --- | --- | --- |
| Constant velocity | 0.248 | 1.390 |
| Constant acceleration | 0.277 | 1.751 |
| GRU with equal weights | 0.316 | 1.561 |
| GRU with distance weights | 0.292 | 1.683 |
| GRU with learned weights | 0.308 | 1.734 |

Test set: 76 vehicles from 39 source records. GRU results average three runs. Each GRU produces six paths; the table uses its highest scored path.

## 8 Ongoing work and issues

The learned weights did not beat the distance weights in these tests. Constant velocity has lower error than the GRU versions on this small test set. Many vehicles move slowly or stay stopped, which can favor a simple method. The sample and training runs are limited, so these results are not a final conclusion.

The final stage will use more source records and examine moving vehicles, turns, and braking. It will include a wider comparison with attention models. It will also test larger input limits and check what changes when nearby traffic or road information is removed. Detailed statistics and error examples will be part of the final report.

## 9 Timeline

November 10 to 22: Expand the data and review the wider model tests. Check that data from related records stay together.

November 23 to 30: Study errors and compare results for different types of motion. Test changes to the nearby traffic and road inputs.

December 1 to 7: Prepare slides and practice the final presentation.

December 8 to 14: Finish the report, check the saved files, and prepare the final package. The syllabus lists December 7 for the presentation and December 14 for the report. These dates are tentative.

## 10 Final deliverables

The final package will include the Python code, a runnable notebook, trained model files, result tables, and example plots. It will include data preparation steps, the data split list, the final report, and presentation slides. Raw registered data and account details will not be shared.

## 11 Team roles

In the proposal, Sriman is assigned data preparation, basic models, and evaluation. Vamsi is assigned model design, use of nearby traffic, and training. Both team members share the analysis, report, and presentation work.

## References

[1] S. Ettinger et al. Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset. ICCV, 2021. https://arxiv.org/abs/2104.10133

[2] A. Vemula, K. Muelling, and J. Oh. Social Attention: Modeling Attention in Human Crowds. ICRA, 2018. https://arxiv.org/abs/1710.04689

[3] B. Lange, J. Li, and M. J. Kochenderfer. Scene Informer: Anchor-based Occlusion Inference and Trajectory Prediction in Partially Observable Environments. ICRA, 2024. https://arxiv.org/abs/2309.13893

[4] N. Nayakanti et al. Wayformer: Motion Forecasting via Simple & Efficient Attention Networks. 2022. https://arxiv.org/abs/2207.05844

