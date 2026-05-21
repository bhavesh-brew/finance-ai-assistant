from flask import Flask, render_template, request, send_file
import pandas as pd
import os

from sklearn.linear_model import LinearRegression
import numpy as np

app = Flask(__name__)

expenses = []

CSV_FILE = 'data/expenses.csv'

@app.route('/', methods=['GET', 'POST'])
def home():

    total_expense = 0
    categories = []
    amounts = []
    suggestions = []

    predicted_expense = 0

    if request.method == 'POST':

        category = request.form['category']
        amount = float(request.form['amount'])

        expense = {
            'category': category,
            'amount': amount
        }

        expenses.append(expense)

        # Save expenses to CSV

        df = pd.DataFrame(expenses)

        df.to_csv(CSV_FILE, index=False)

    for expense in expenses:

        total_expense += expense['amount']

        categories.append(expense['category'])

        amounts.append(expense['amount'])

    # AI Financial Suggestions

    if total_expense > 5000:

        suggestions.append(
            "Your spending is high this month. Try reducing expenses."
        )

    for expense in expenses:

        if expense['category'].lower() == 'shopping':

            suggestions.append(
                "Reduce shopping expenses to improve savings."
            )

        if expense['category'].lower() == 'travel':

            suggestions.append(
                "Travel expenses are high. Plan a monthly budget."
            )

    # Machine Learning Prediction

    if len(amounts) >= 2:

        X = np.array(range(len(amounts))).reshape(-1, 1)

        y = np.array(amounts)

        model = LinearRegression()

        model.fit(X, y)

        next_index = np.array([[len(amounts)]])

        predicted_expense = round(
            model.predict(next_index)[0],
            2
        )

    return render_template(

        'index.html',

        expenses=expenses,
        total=total_expense,
        categories=categories,
        amounts=amounts,
        suggestions=suggestions,
        predicted_expense=predicted_expense
    )

@app.route('/download')

def download_report():

    return send_file(
        CSV_FILE,
        as_attachment=True
    )

if __name__ == '__main__':
    app.run(debug=True)