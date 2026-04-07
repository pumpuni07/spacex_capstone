#!/usr/bin/env python
# Final Assignment: Part 2 - Create Dashboard using Plotly and Dash
# XYZAutomotives - Recession Impact Analysis Dashboard

import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Load Data ──────────────────────────────────────────────────────────────────
url = ("https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
       "IBMDeveloperSkillsNetwork-DV0101EN-SkillsNetwork/Data%20Files/"
       "historical_automobile_sales.csv")
df = pd.read_csv(url)

year_list = sorted(df['Year'].unique().tolist())

# ── TASK 2.1: Create Dash Application ─────────────────────────────────────────
app = dash.Dash(__name__)
app.title = "XYZAutomotives: Recession Impact on Automobile Sales"

# ── TASK 2.2 & 2.3: Layout with Dropdowns and Output Division ─────────────────
app.layout = html.Div(
    style={'fontFamily': 'Arial, sans-serif', 'backgroundColor': '#f4f6f9', 'padding': '20px'},
    children=[

        # Header
        html.H1(
            "XYZAutomotives: Recession Impact on Automobile Sales Dashboard",
            style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': '10px'}
        ),
        html.Hr(style={'borderColor': '#2c3e50'}),

        # Controls row
        html.Div(
            style={'display': 'flex', 'gap': '40px', 'alignItems': 'center',
                   'marginBottom': '20px', 'padding': '15px',
                   'backgroundColor': '#ffffff', 'borderRadius': '8px',
                   'boxShadow': '0 2px 6px rgba(0,0,0,0.1)'},
            children=[
                # TASK 2.2: Dropdown 1 – Report Type
                html.Div([
                    html.Label("Select Report Type:", style={'fontWeight': 'bold', 'color': '#2c3e50'}),
                    dcc.Dropdown(
                        id='dropdown-statistics',
                        options=[
                            {'label': 'Yearly Statistics',    'value': 'Yearly Statistics'},
                            {'label': 'Recession Period Statistics', 'value': 'Recession Period Statistics'},
                        ],
                        value='Recession Period Statistics',
                        placeholder='Select Report Type...',
                        style={'width': '320px'}
                    )
                ]),

                # TASK 2.2: Dropdown 2 – Year (enabled only for Yearly Statistics)
                html.Div([
                    html.Label("Select Year:", style={'fontWeight': 'bold', 'color': '#2c3e50'}),
                    dcc.Dropdown(
                        id='select-year',
                        options=[{'label': str(y), 'value': y} for y in year_list],
                        value=year_list[0],
                        placeholder='Select Year...',
                        style={'width': '200px'}
                    )
                ]),
            ]
        ),

        # TASK 2.3: Output division
        html.Div(
            id='output-container',
            className='chart-grid',
            style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr',
                   'gap': '20px', 'marginTop': '10px'}
        )
    ]
)


# ── TASK 2.4: Callbacks ────────────────────────────────────────────────────────

# Enable/disable year dropdown based on report type
@app.callback(
    Output('select-year', 'disabled'),
    Input('dropdown-statistics', 'value')
)
def update_year_dropdown(selected_statistics):
    return selected_statistics == 'Recession Period Statistics'


# Main callback: update charts based on selected statistics and year
@app.callback(
    Output('output-container', 'children'),
    [Input('dropdown-statistics', 'value'),
     Input('select-year', 'value')]
)
def update_output_container(selected_statistics, input_year):

    # ── TASK 2.5: Recession Report Statistics ─────────────────────────────────
    if selected_statistics == 'Recession Period Statistics':
        recession_data = df[df['Recession'] == 1]

        # Chart R1: Average Automobile Sales per Year during Recession
        yearly_rec_sales = recession_data.groupby('Year')['Automobile_Sales'].mean().reset_index()
        R_chart1 = dcc.Graph(figure=px.line(
            yearly_rec_sales, x='Year', y='Automobile_Sales',
            title='Average Automobile Sales During Recession Years',
            markers=True,
            color_discrete_sequence=['tomato']
        ))

        # Chart R2: Average Automobile Sales by Vehicle Type during Recession
        avg_sales_vtype = recession_data.groupby('Vehicle_Type')['Automobile_Sales'].mean().reset_index()
        R_chart2 = dcc.Graph(figure=px.bar(
            avg_sales_vtype, x='Vehicle_Type', y='Automobile_Sales',
            title='Average Sales by Vehicle Type During Recession',
            color='Vehicle_Type',
            color_discrete_sequence=px.colors.qualitative.Set2
        ))

        # Chart R3: Pie – Total Advertising Expenditure Share (Recession vs Non-Recession)
        ad_share = df.groupby('Recession')['Advertising_Expenditure'].sum().reset_index()
        ad_share['Period'] = ad_share['Recession'].map({0: 'Non-Recession', 1: 'Recession'})
        R_chart3 = dcc.Graph(figure=px.pie(
            ad_share, names='Period', values='Advertising_Expenditure',
            title='Advertising Expenditure Share: Recession vs Non-Recession',
            color_discrete_sequence=['steelblue', 'tomato']
        ))

        # Chart R4: Unemployment Rate Effect on Sales by Vehicle Type
        unemp_vtype = recession_data.groupby(['Unemployment_Rate', 'Vehicle_Type'])['Automobile_Sales'].mean().reset_index()
        R_chart4 = dcc.Graph(figure=px.line(
            unemp_vtype, x='Unemployment_Rate', y='Automobile_Sales',
            color='Vehicle_Type',
            title='Unemployment Rate vs Sales by Vehicle Type (Recession)',
            markers=True
        ))

        return [R_chart1, R_chart2, R_chart3, R_chart4]

    # ── TASK 2.6: Yearly Report Statistics ────────────────────────────────────
    elif selected_statistics == 'Yearly Statistics' and input_year:
        yearly_data = df[df['Year'] == input_year]

        # Chart Y1: Yearly Automobile Sales over all years
        yearly_sales = df.groupby('Year')['Automobile_Sales'].mean().reset_index()
        Y_chart1 = dcc.Graph(figure=px.line(
            yearly_sales, x='Year', y='Automobile_Sales',
            title='Yearly Average Automobile Sales (All Years)',
            markers=True,
            color_discrete_sequence=['steelblue']
        ).add_vline(x=input_year, line_dash='dash', line_color='red',
                    annotation_text=f'Selected: {input_year}'))

        # Chart Y2: Monthly Automobile Sales for Selected Year
        monthly_sales = yearly_data.groupby('Month')['Automobile_Sales'].sum().reset_index()
        Y_chart2 = dcc.Graph(figure=px.line(
            monthly_sales, x='Month', y='Automobile_Sales',
            title=f'Monthly Automobile Sales in {input_year}',
            markers=True,
            color_discrete_sequence=['darkorange']
        ))

        # Chart Y3: Average Vehicles Sold by Type in Selected Year
        avg_vtype = yearly_data.groupby('Vehicle_Type')['Automobile_Sales'].mean().reset_index()
        Y_chart3 = dcc.Graph(figure=px.bar(
            avg_vtype, x='Vehicle_Type', y='Automobile_Sales',
            title=f'Average Sales by Vehicle Type in {input_year}',
            color='Vehicle_Type',
            color_discrete_sequence=px.colors.qualitative.Pastel
        ))

        # Chart Y4: Total Advertising Expenditure by Vehicle Type for Selected Year
        ad_vtype = yearly_data.groupby('Vehicle_Type')['Advertising_Expenditure'].sum().reset_index()
        Y_chart4 = dcc.Graph(figure=px.pie(
            ad_vtype, names='Vehicle_Type', values='Advertising_Expenditure',
            title=f'Advertising Expenditure by Vehicle Type in {input_year}',
            color_discrete_sequence=px.colors.qualitative.Set3
        ))

        return [Y_chart1, Y_chart2, Y_chart3, Y_chart4]

    return []


# ── Run Server ─────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=8050)
