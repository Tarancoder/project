import pandas as pd
import random
from datetime import datetime, timedelta

# Lists of values
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

meal_types = ["Breakfast", "Lunch", "Dinner"]

dishes = {
    "Breakfast": [
        "Aloo Paratha", "Poha", "Idli", "Upma", "Bread Omelette",
        "Chole Bhature", "Sandwich", "Poori Sabzi"
    ],
    "Lunch": [
        "Rajma Rice", "Dal Rice", "Paneer Butter Masala",
        "Chole Rice", "Veg Biryani", "Kadhi Chawal",
        "Mix Veg", "Shahi Paneer"
    ],
    "Dinner": [
        "Dal Makhani", "Paneer", "Jeera Rice",
        "Roti Sabzi", "Veg Pulao", "Chole",
        "Aloo Gobhi", "Matar Paneer"
    ]
}

data = []

start_date = datetime(2026, 1, 1)

for i in range(500):

    date = start_date + timedelta(days=i % 180)

    day = days[date.weekday()]

    meal = random.choice(meal_types)

    dish = random.choice(dishes[meal])

    taste = random.randint(2, 5)
    quantity = random.randint(2, 5)
    freshness = random.randint(2, 5)
    cleanliness = random.randint(2, 5)

    overall = round((taste + quantity + freshness + cleanliness) / 4)

    data.append([
        date.strftime("%d-%m-%Y"),
        day,
        meal,
        dish,
        taste,
        quantity,
        freshness,
        cleanliness,
        overall
    ])

columns = [
    "Date",
    "Day",
    "Meal_Type",
    "Dish_Name",
    "Taste_Rating",
    "Quantity_Rating",
    "Freshness_Rating",
    "Cleanliness_Rating",
    "Overall_Rating"
]

df = pd.DataFrame(data, columns=columns)

df.to_csv("hostel_meal_dataset.csv", index=False)

print(df.head())

print("\nDataset Created Successfully!")