# Theory quiz 1

**11 December 2026 · 60 minutes**

Work on paper. A calculator is allowed. Choose one option per question unless the question calls for multiple answers. For those questions, select every correct option and no others.

## Section 1 · Evaluation on imbalanced data

### Question 1 · 2 marks

A rare disease affects 5% of patients. A model always predicts "no disease". What are its accuracy, recall (sensitivity) and specificity?

- **A.** Accuracy 95%, recall 95%, specificity 0%
- **B.** Accuracy 95%, recall 100%, specificity 0%
- **C.** Accuracy 95%, recall 0%, specificity 100%
- **D.** Accuracy 5%, recall 0%, specificity 100%

### Question 2 · 2 marks

1% of emails are spam. A filter catches 90% of spam (recall 0.9) and wrongly flags 1% of normal emails (false positive rate 0.01). What is its precision, approximately?

- **A.** 90%
- **B.** 99%
- **C.** 9%
- **D.** 48%

### Question 3 · 2 marks

A classifier has precision 0.5 and recall 0.9. What is its F1-score?

- **A.** 0.70
- **B.** 0.64
- **C.** 0.45
- **D.** 0.67

### Question 4 · 2 marks

For the 1%-spam filter, F1 is preferred over accuracy. Which reason is correct?

- **A.** F1 is the arithmetic mean of precision and recall, so a strong precision can make up for a weak recall.
- **B.** F1 counts true negatives, so it rewards the filter for correctly letting the 99% of normal email through.
- **C.** F1 is high only when both precision and recall are high, and it never uses true negatives, so the huge number of easy normal emails cannot inflate it.
- **D.** F1 is equal to accuracy when the classes are balanced, and it corrects accuracy automatically when they are not.

### Question 5 · 2 marks

Which statement about precision and recall is correct?

- **A.** Recall depends on the class prior: if spam becomes rarer, the same filter has lower recall.
- **B.** A filter that flags only the single most obvious spam email can have precision 100% and recall close to 0%.
- **C.** Precision does not depend on the class prior, which is why it is safe on imbalanced data.
- **D.** Flagging every email as spam gives precision 100%, because no spam is missed.

## Section 2 · AI ethics (select all good answers)

Marks only if you select exactly the set of good answers.

### Question 6 · 1 mark

A trolley is heading towards a mystery bus with a 50% chance of containing two people. You can pull the lever to divert it to the other track, hitting a mystery bus with a 10% chance of 10 people instead. What should you do? (select all good answers)

- **A.** Pull the lever because it saves more lives.
- **B.** Do not pull the lever because it saves more lives.
- **C.** Neither option saves more lives.
- **D.** It is a moral dilemma. It should not be solved with a probability equation alone.

### Question 7 · 1 mark

An AI system that screens job applicants favours candidates from one socioeconomic background because of historical data. To address fairness, the company must (select all good answers):

- **A.** Ignore the bias, since the AI reflects past decisions, which may be considered fair.
- **B.** Adjust the AI to remove the bias, at the risk of losing historical consistency.
- **C.** Collect new, more diverse data and retrain the AI, potentially delaying hiring.
- **D.** Use a combination of adjustments and retraining, while considering the cost and time.

### Question 8 · 1 mark

What is a possible ethical resolution for the fair use of copyrighted material in AI training? (select all good answers)

- **A.** Only using data that is explicitly labelled as free to use.
- **B.** Negotiating agreements with content owners for data usage.
- **C.** Implementing a system to track and credit original content creators.
- **D.** Limiting AI training to non-commercial data sources.

## Section 3 · k-means by hand

Ten points (x, y):  
1: (1.90, 0.97)   2: (1.76, 0.84)   3: (2.32, 1.63)   4: (2.31, 2.09)   5: (1.14, 2.11)  
6: (5.02, 3.02)   7: (5.74, 3.84)   8: (2.25, 3.47)   9: (4.71, 3.60)   10: (3.17, 4.96)  
k = 2, Euclidean distance. Initial centres: A = point 1 = (1.90, 0.97), B = point 10 = (3.17, 4.96).

### Question 9 · 2 marks

After the first assignment step, which points belong to cluster A?

- **A.** 1, 2, 3, 4, 5, 8
- **B.** 1, 2, 3, 5
- **C.** 1, 2, 3, 4, 5
- **D.** 1, 2, 3, 4

### Question 10 · 2 marks

What is the distance from point 8 to its nearest initial centre?

- **A.** 2.524
- **B.** 3.066
- **C.** 1.490
- **D.** 1.751

### Question 11 · 2 marks

What are the new centres after the update step?

- **A.** A = (1.947, 1.852), B = (4.660, 3.855)
- **B.** A = (1.886, 1.528), B = (4.178, 3.778)
- **C.** A = (1.886, 1.528), B = (4.430, 3.482)
- **D.** A = (2.073, 1.382), B = (4.178, 3.778)

### Question 12 · 2 marks

Run the next assignment step with the new centres. What happens?

- **A.** Point 8 moves to cluster A, because it is now closer to the new centre A.
- **B.** No point changes cluster, so k-means has converged.
- **C.** Point 5 moves to cluster B.
- **D.** Points 8 and 10 swap clusters.

### Question 13 · 2 marks

Why does k-means always stop after a finite number of iterations?

- **A.** The centres move by a factor smaller than 1 each step (a contraction), so they converge to the global optimum.
- **B.** Each point can change cluster at most once, so at most n iterations are needed.
- **C.** k-means always reaches the unique global minimum of the within-cluster sum of squares, so it must stop.
- **D.** There are finitely many partitions, and every iteration that changes the partition strictly lowers the within-cluster sum of squares, so no partition can repeat.

## Section 4 · Counting Transformer parameters

DALL-E turns images into tokens with a discrete VAE and models them with a Transformer. Vocabulary V = 8192 tokens, model width d = 512, feed-forward width f = 2048.

### Question 14 · 2 marks

How many parameters are in the token embedding matrix?

- **A.** 4,194,816
- **B.** 8,388,608
- **C.** 4,194,304
- **D.** 2,097,152

### Question 15 · 2 marks

The feed-forward block is Linear(d, f), then a nonlinearity, then Linear(f, d), both with biases. How many parameters does it have?

- **A.** 2,097,152
- **B.** 2,099,712
- **C.** 2,099,200
- **D.** 4,194,304

### Question 16 · 2 marks

Multi-head self-attention uses query, key, value and output projections, each d x d with a bias. How many parameters does it have, with 8 heads?

- **A.** 1,050,624
- **B.** 787,968
- **C.** 8,404,992
- **D.** 1,048,576

## Section 5 · The kernel perceptron

Perceptron on (x_1, y_1), ..., (x_m, y_m), labels y_i in {-1, +1}, w starts at 0:  
repeat: pick i; if y_i &lt;w, x_i> &lt;= 0 then w &lt;- w + y_i x_i.

### Question 17 · 2 marks

At any time, w = sum_i alpha_i y_i x_i. What is alpha_i?

- **A.** The margin of example i.
- **B.** The number of times example i was selected, whether or not it caused an update.
- **C.** A Lagrange multiplier between 0 and C, as in a soft-margin SVM.
- **D.** The number of times example i caused an update.

### Question 18 · 2 marks

How do you classify a new point x in the feature space of a kernel k(x, z) = &lt;phi(x), phi(z)> without ever computing phi?

- **A.** sgn( sum_i alpha_i k(x_i, x) )
- **B.** sgn( sum_i alpha_i y_i k(x_i, x) )
- **C.** sgn( sum_i y_i k(x_i, x) )
- **D.** sgn( k(w, x) ) with w = sum_i alpha_i y_i x_i

### Question 19 · 2 marks

The kernel is modified to k~(x, z) = k(x, z) + a delta(x, z), with a > 0 and delta = 1 if x = z, else 0. Its kernel matrix is K~ = K + aI. Why is K~ always invertible?

- **A.** Because any kernel matrix of distinct points is invertible.
- **B.** Because the kernel is normalised, so the diagonal of K is 1.
- **C.** Because K is positive semi-definite, so every eigenvalue of K + aI is at least a > 0.
- **D.** Because delta is itself a valid kernel.

### Question 20 · 2 marks

With a normalised kernel (k(x, x) = 1), m = 50 distinct training points and a = 0.5, the perceptron bound R^2 / gamma^2 &lt;= m(1 + a)/a gives at most how many updates?

- **A.** 100
- **B.** 75
- **C.** 150
- **D.** 300

## Section 6 · An MDP by hand

3 x 3 grid:  s1 s2 s3 / s4 s5 s6 / s7 s8 s9. Actions up, down, left, right; moving off the grid means staying put.  
Rewards: R(s1, attempt right) = 1, R(s2, attempt down) = 2, all other rewards 0.  
Transitions: with probability 0.7 the chosen direction; with 0.1 each the agent moves left, right, or down instead.  
gamma = 0.9. Policy pi: "attempt right" in s1, "attempt down" in every other state.

### Question 21 · 2 marks

From s1, the agent attempts right. Where does it end up?

- **A.** s2 with 0.7, s1 with 0.1, s4 with 0.1, s3 with 0.1
- **B.** s2 with 0.8, s4 with 0.2
- **C.** s2 with 0.8, s1 with 0.1, s4 with 0.1
- **D.** s2 with 0.7, s1 with 0.2, s4 with 0.1

### Question 22 · 1 mark

With V initialised to 0, what is the first Q-learning-style backup Q(s1, right) = R + gamma sum P V?

- **A.** 0.9
- **B.** 1
- **C.** 0.8
- **D.** 1.72

### Question 23 · 2 marks

Under policy pi, which states have value exactly 0?

- **A.** s7, s8, s9 only
- **B.** s3 to s9
- **C.** No state: every state can eventually collect a reward
- **D.** s4 to s9

### Question 24 · 3 marks

What is V^pi(s1)? (Solve the three Bellman equations for s1, s2, s3.)

- **A.** 2.904
- **B.** 2.282
- **C.** 2.663
- **D.** 2.623

### Question 25 · 2 marks

What is V^pi(s3)?

- **A.** 0
- **B.** 0.203
- **C.** 0.226
- **D.** 2.282
