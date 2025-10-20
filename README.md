# Predicting Bus Demand into Nairobi — Zindi Hackathon

## About the Hackathon

This hackathon started 12 years ago and continues to challenge data scientists to solve real-world problems using machine learning.

Nairobi, the capital of Kenya, is one of the most traffic-heavy cities in Africa. Every day, thousands of people travel into the city from towns like Kisii, Keroka, and many others. They come for work, business, or to visit friends and family. The traffic, especially near the city, can make travel times very long.

This competition asks an important question:  
**Can we predict how many people will book bus tickets into Nairobi based on traffic patterns and historical data?**

By understanding when and where people are most likely to travel, bus companies can better plan their schedules, manage their vehicles, and serve customers more effectively.

## Goal of the Challenge

The goal is to build a model that predicts how many tickets will be sold for bus rides into Nairobi. The data includes:

- Historical traffic data from Uber Movement  
- Bus ticket sales from Mobiticket  
- Details like the origin town, travel time, bus type, seating, and capacity

Participants are also allowed to create their own traffic datasets using Uber’s platform to improve their predictions.

## Why It Matters

This model can help:

- Predict demand for bus rides  
- Manage buses and resources better  
- Send alerts or offers to passengers  
- Improve customer experience  
- Offer useful services like travel insurance

Solving this problem is a step toward reducing traffic issues in Nairobi — and improving travel for thousands of people every day.

Let’s build something that makes a real impact!

---
## 🔍 How the Code Works

This project builds a machine learning model to predict how many tickets will be sold for buses entering Nairobi. It uses historical ticket sales data and traffic patterns, with LightGBM as the prediction engine.

---

## 1. Load and Prepare the Data
- Read the training data from a CSV file
- Combine `travel_date` and `travel_time` into a single datetime column (`travel_dt`)
- Drop rows with invalid or missing datetime values

## 2. Group Data by Ride
- Group data by `ride_id` to treat each ride as a unique record
- Count how many tickets were sold
- Keep other important details like `travel_from`, `car_type`, `max_capacity`, and `travel_dt`

## 3. Feature Engineering
- Create features from datetime:
  - `hour`, `day_of_week`, `month`, `day`
  - `is_weekend` — whether the ride is on Saturday or Sunday
- Estimate how busy the hour was (`bus_density`)
- Classify vehicles as either `bus` or `shuttle` (`capacity_bin`)
- Add a placeholder `is_holiday` column

## 4. Define the Target Variable
- Create a new column `demand_ratio`:
- demand_ratio = tickets_sold / max_capacity
- This ratio is what the model will try to predict

## 5. Encode Categorical Columns
- Convert text values to numbers using one-hot encoding:
- `travel_from`
- `capacity_bin`

## 6. Train the Model
- Split the data into training and validation sets
- Use the **LightGBM** algorithm to train a regression model
- Use early stopping to avoid overfitting

## 7. Evaluate the Model
- Predict demand ratios for the validation set
- Convert them to predicted ticket counts using `predicted_ratio * max_capacity`
- Evaluate performance using **Mean Absolute Error (MAE)**

## 8. Prepare the Test Data
- Load test dataset and process it just like the training data
- Ensure all the required features exist, adding any missing columns

## 9. Make Predictions
- Predict the demand ratio for each ride in the test set
- Convert the predicted ratio to ticket count
- Clip values to prevent negative or overly large results

## 10. Create Submission File
- Build the final submission CSV file with:
- `ride_id`
- `number_of_ticket` (rounded predictions)
- Save it for submission on the Zindi platform

With this pipeline, the model can predict how many passengers are expected per ride — helping bus operators manage resources and improve service.

---

## My Result & How to Check

I achieved a final score of **4.45** in this competition on Zindi.  
You can view the challenge details and leaderboard here:  
🔗 [Traffic Jam: Predicting People’s Movement into Nairobi](https://zindi.africa/competitions/traffic-jam-predicting-peoples-movement-into-nairobi)

I’ve also included my **prediction file** in this repository.

If you want to verify or test it yourself:

1. Download the prediction CSV file (`predictions.csv`)
2. Submit it directly to Zindi's competition page
3. Compare the score you get — it should match mine  
4. Or run the full pipeline yourself and generate a new prediction

> ⚠️ If you don't trust my result, feel free to test it out on your own using the code and test data provided!

---

## Understanding the Score: MAE (Mean Absolute Error)

This competition uses **Mean Absolute Error (MAE)** to measure how good your predictions are.

### What is MAE?

MAE tells us **how far off your predictions are — on average**.

It looks at the difference between the actual number of tickets sold and the number your model predicted, for each bus ride.

Then it takes the average of those differences.

---

### Simple Example:

If your predictions were:

- You predicted **50** tickets, but the real number was **55** → error = 5  
- You predicted **30**, but it was **28** → error = 2  
- You predicted **100**, but it was **96** → error = 4  

Then:

MAE = (5 + 2 + 4) / 3 = 3.67


This means your model was off by **about 3.67 tickets per ride**, on average.

---

### What Does My Score of **4.45** Mean?

Your final score on Zindi was **4.45**.

In super easy words:

> 💬 **On average, your model was only off by about 4 to 5 tickets per bus ride.**

This is a not **very solid performance**, showing that your predictions were quite close to the real numbers for most rides.

---

### The Lower the MAE, the Better!

- A lower MAE means your predictions are more accurate  
- A score of **0** would mean you predicted everything perfectly (very rare)  
- In real-world problems, MAE between 2–3 is considered strong for this kind of data

---

## 🙇‍♂️ Personal Note

I want to share a little about myself.

I'm currently preparing for the **JEE Mains** — one of the toughest entrance exams in India. Because of that, I haven't had much time to focus deeply on improving my code or experimenting with different models and techniques in this competition.

Despite the limited time, I was still able to participate and achieve a score of **4.45**, which I'm proud of.

My goal for now is at least study at **IIIT Hyderabad**, and I'm working hard toward that goal. I also hope to earn a **scholarship** to support my education.

Of course, not everything goes exactly as planned — but I'm committed to trying my best, both in academics and in life.

Thank you for taking the time to check out my work!

---
