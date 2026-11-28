# Simple Linear Regression

Tap an icon to open a topic. Drag the sliders and press the buttons to see how the maths behaves.

## 🧠 What is it?

Simple linear regression predicts a **number** from **one input** by drawing the best straight line through your data. It is **supervised** learning, because the training data already contains the right answers.

Example: give the model a new **weight** and it predicts a **height**.

new weight → \[ model \] → predicted height

## 📋 The data

| Weight (x) | Height (y) |
| --- | --- |
| 74 | 170 cm |
| 80 | 180 cm |
| 75 | 175.5 cm |

**x** is the input feature. **y** is the output you want to predict. The gap between a real y and the line’s prediction ŷ is the **error**: error = y − ŷ

## 📏 The line

hθ(x) = θ0 + θ1·x

θ0 is the **intercept** (the height of the line at x = 0). θ1 is the **slope** (how much y rises when x grows by 1). Try to get the error to zero for the points (1,1), (2,2), (3,3).

θ0 (intercept): θ1 (slope):

Cost J =

The green dashed lines are the errors. Smaller errors mean a smaller J.

## 🎯 The cost

The cost function adds up all the squared errors and averages them, so one number tells you how bad the line is.

J = 1/(2m) × Σ (hθ(x) − y)²

To keep it simple, set θ0 = 0 and change only θ1. Plotting J against θ1 gives a U shape. The bottom of the U is the best θ1.

θ1:

Cost J =

At θ1 = 0.5 the cost is about 0.58. At θ1 = 0 it is about 2.33. At θ1 = 1 it is 0.

## ⛰️ Gradient descent

Picture a ball rolling down the U. At each step it checks the slope and moves downhill.

θ := θ − α × slope

Learning rate α:

Step **0** θ1 = **0** slope = **0** J = **0**

Start at θ1 = 0. A negative slope pushes θ1 up, a positive slope pushes it down.

Try α = 0.01 (slow), 0.1 (smooth) and 0.5 (overshoots and blows up).

## 🧮 Update rules

The slopes come from differentiation. The 2 from the square cancels the 2 in 1/(2m), which is why that 2 is there. Update both θ values at the same time:

θ0 := θ0 − α · (1/m) Σ (hθ(x) − y)

θ1 := θ1 − α · (1/m) Σ (hθ(x) − y) · x

1. Start with θ0 = 0 and θ1 = 0.
2. Predict y for every point.
3. Work out both slopes.
4. Update θ0 and θ1 together.
5. Repeat until the cost stops falling.

## 📖 Glossary

Tap a word.

Pick a word above to see its meaning.