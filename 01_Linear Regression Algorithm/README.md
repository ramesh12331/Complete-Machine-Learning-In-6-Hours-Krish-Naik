# Simple Linear Regression (For Beginners)

These notes explain Simple Linear Regression in plain English. Follow the sections in order.

---

## 1. What is Simple Linear Regression?

- It is a **Supervised Machine Learning** method.
- "Supervised" means we train the model with data where the correct answers are already known.
- It is used for **regression**, which means predicting a **number** (for example, height).
- "Simple" means we use only **one input**.

**Example:** Predict a person's **height** from their **weight**.

```
New weight  --->  [ Model ]  --->  Predicted height
                      ^
                 trained using
            Simple Linear Regression
```

---

## 2. The Dataset

| Weight (x) | Height (y) |
|-----------|-----------|
| 74        | 170 cm    |
| 80        | 180 cm    |
| 75        | 175.5 cm  |
| ...       | ...       |

- **x** is the **input feature** (weight). It is also called the independent feature.
- **y** is the **output** (height). It is also called the dependent feature.

---

## 3. The Best Fit Line

If you plot the data on a graph (weight on the x-axis, height on the y-axis), the points look roughly like a line.

- We draw a straight line through the points. This is the **best fit line**.
- No line is perfect, so each point is a little above or below the line.
- The gap between a real point and the line is called the **error**.

```
Error = y - ŷ
```

- **y** is the real value.
- **ŷ** (say "y-hat") is the value the line predicts.

**Our goal:** find the line where the total error is as **small as possible**.

---

## 4. The Equation of the Line (the Hypothesis)

You may know this from school: `y = mx + c`

Machine learning uses different names for the same thing:

| School maths | Statistics | Machine learning |
|-------------|-----------|------------------|
| `y = mx + c` | `y = β0 + β1x` | **`hθ(x) = θ0 + θ1x`** |

What the symbols mean:

- **θ0 (theta zero)** is the **intercept**. It is the value of the line when x = 0.
- **θ1 (theta one)** is the **slope** (also called the **coefficient**). It tells you how much y changes when x increases by 1.
- **hθ(x)** is the **prediction** (ŷ).

**More than one input?** The same idea extends to many features:

```
hθ(x) = θ0 + θ1x1 + θ2x2 + θ3x3 + ... + θnxn
```

---

## 5. Why Do We Need to Find θ0 and θ1?

Many different lines can be drawn through the same data. Each line has its own θ0 and θ1.

- Some lines are close to the points (small error).
- Some lines are far from the points (big error).

We need to pick the θ0 and θ1 that give the **minimum error**.

---

## 6. The Cost Function (How We Measure the Error)

We need one number that says "how bad is this line?" This is the **cost function**:

```
J(θ0, θ1) = 1/(2m) × Σ ( hθ(x⁽ⁱ⁾) − y⁽ⁱ⁾ )²
```

In simple words:

1. For each data point, find the error: **predicted − real**.
2. **Square** it, so there are no negative values and big mistakes count more.
3. **Add** all the squared errors.
4. **Divide** by 2m to get the average (m = number of data points).

This is also called **Mean Squared Error (MSE)**.

**Our final aim:** make `J(θ0, θ1)` as small as possible.

---

## 7. A Small Example

To keep it easy, set **θ0 = 0**. Then the line is `hθ(x) = θ1 · x`.

Dataset:

| x | y |
|---|---|
| 1 | 1 |
| 2 | 2 |
| 3 | 3 |

**Try θ1 = 1**

- Predictions: 1, 2, 3 (a perfect match)
- `J = 1/(2×3) × [(1−1)² + (2−2)² + (3−3)²] = 0`
- The error is **zero**.

**Try θ1 = 0.5**

- Predictions: 0.5, 1, 1.5
- `J = 1/(2×3) × [(0.5−1)² + (1−2)² + (1.5−3)²] ≈ 0.58`

**Try θ1 = 0**

- Predictions: 0, 0, 0
- `J = 1/(2×3) × [(0−1)² + (0−2)² + (0−3)²] ≈ 2.3`

| θ1  | J (error) |
|-----|-----------|
| 0   | about 2.3 |
| 0.5 | about 0.58 |
| 1   | 0 (best) |

If you plot J against θ1, you get a **U-shaped curve**. The lowest point of the U is the **global minimum**, which is the best value of θ1.

```
J
|\                 /
| \               /
|  \             /
|   \___     ___/
|       \___/   <-- global minimum (lowest error)
+------------------------ θ1
```

---

## 8. Gradient Descent (How the Computer Finds the Best θ)

We cannot try every value by hand. **Gradient Descent** finds the bottom of the U for us.

**Idea:** Imagine standing on the side of a valley. You take small steps downhill until you reach the bottom.

### The update rule

```
Repeat until convergence {
    θj := θj − α × ∂J/∂θj
}
```

- **:=** means "update to a new value".
- **α (alpha)** is the **learning rate**. It is the size of each step. A common small value is `0.001`.
- **∂J/∂θj** is the **slope** (derivative) of the cost curve at the current point.
- **Convergence** means we have reached the bottom and the values stop changing.

### Why it works

| Where you are | Slope | What happens |
|---------------|-------|--------------|
| Right side of the U | Positive (+) | `θ = θ − (positive)`, so θ **decreases** and moves left |
| Left side of the U | Negative (−) | `θ = θ − (negative)`, so θ **increases** and moves right |

Either way, θ moves **towards the bottom**.

### Choosing the learning rate (α)

- **Too big:** you jump over the bottom and may never settle.
- **Too small:** you reach the bottom, but it takes a very long time.

---

## 9. The Maths Behind the Update (Short Version)

We need the slope of J for both θ0 and θ1. Two basic derivative rules are used:

- `d/dx (xⁿ) = n · xⁿ⁻¹`
- `d/dx (x²) = 2x`

The **2** that comes down from the square cancels the **2** in `1/(2m)`. That is why the cost function has `1/2` in it, to keep the maths clean.

Results:

```
∂J/∂θ0 = (1/m) × Σ ( hθ(x⁽ⁱ⁾) − y⁽ⁱ⁾ )
∂J/∂θ1 = (1/m) × Σ ( hθ(x⁽ⁱ⁾) − y⁽ⁱ⁾ ) × x⁽ⁱ⁾
```

The extra `× x` appears for θ1 because θ1 is multiplied by x in the equation.

---

## 10. Final Algorithm (Summary)

```
Repeat until convergence {

    θ0 := θ0 − α × (1/m) × Σ ( hθ(x⁽ⁱ⁾) − y⁽ⁱ⁾ )

    θ1 := θ1 − α × (1/m) × Σ ( hθ(x⁽ⁱ⁾) − y⁽ⁱ⁾ ) × x⁽ⁱ⁾

}
```

**Important:** update **both** θ0 and θ1 at the same time. Calculate both slopes first, then change both values.

### Step by step

1. Start with any θ0 and θ1 (for example 0 and 0).
2. Predict y for every data point.
3. Calculate the errors.
4. Calculate the slopes for θ0 and θ1.
5. Update θ0 and θ1.
6. Repeat steps 2 to 5 until the error stops getting smaller.
7. You now have the best fit line. Use it to predict new values.

---

## 11. Python Code Example

```python
import numpy as np

X = np.array([1, 2, 3], dtype=float)
y = np.array([1, 2, 3], dtype=float)
m = len(X)

theta0, theta1 = 0.0, 0.0
alpha = 0.1   # learning rate

for i in range(2000):
    error = (theta0 + theta1 * X) - y       # predicted - real
    grad0 = error.sum() / m                 # slope for theta0
    grad1 = (error * X).sum() / m           # slope for theta1
    theta0 -= alpha * grad0                 # update both together
    theta1 -= alpha * grad1

print(theta0, theta1)   # about 0.0 and 1.0
```

---

## 12. Quick Glossary

| Term | Meaning |
|------|---------|
| Supervised learning | Learning from data that has correct answers |
| Regression | Predicting a number |
| Feature (x) | The input |
| Target (y) | The output we want to predict |
| Hypothesis hθ(x) | The prediction line `θ0 + θ1x` |
| Intercept (θ0) | Value of the line when x = 0 |
| Slope / Coefficient (θ1) | How steeply the line rises |
| Error | Real value − predicted value |
| Cost function J | One number that measures how wrong the line is |
| Gradient Descent | Method to reduce the cost step by step |
| Learning rate (α) | Size of each step |
| Convergence | Reaching the lowest error |
| Global minimum | The lowest point of the cost curve |

---

## Key Takeaways

1. Linear regression fits a straight line: `hθ(x) = θ0 + θ1x`.
2. The cost function `J` tells us how wrong the line is.
3. Gradient descent changes θ0 and θ1 step by step to make `J` smaller.
4. The smaller the cost, the better the line fits the data.