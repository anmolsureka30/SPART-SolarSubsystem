"""
Visualization module for solar-powered airship simulation.
Generates interactive plots of power, energy, flight path, and weather data using Plotly.

References:
- Plotly Documentation: https://plotly.com/python/
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from pathlib import Path
import logging
from config import VISUALIZATION, PATHS
import datetime

class SolarAirshipVisualizer:
    """Handles visualization of solar airship simulation results."""
    
    def __init__(self, output_dir: str = str(PATHS['visualizations'])):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)

    def plot_power_generation(self, power_data: pd.DataFrame):
        """Create interactive plots for power generation analysis."""
        try:
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=(
                    'Power Generation Over Time',
                    'System Losses and Panel Temperature',
                    'Power by Time of Day',
                    'Cumulative Energy Generation'
                ),
                vertical_spacing=0.1,
                specs=[[{'secondary_y': False}, {'secondary_y': True}],
                       [{'secondary_y': False}, {'secondary_y': False}]]
            )

            fig.add_trace(
                go.Scatter(
                    x=power_data['timestamp'], y=power_data['dc_power'],
                    name='DC Power', line=dict(color=VISUALIZATION['power_graph_color'])
                ),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(
                    x=power_data['timestamp'], y=power_data['ac_power'],
                    name='AC Power', line=dict(color='#FF9800')
                ),
                row=1, col=1
            )
            fig.update_xaxes(title_text="Time", row=1, col=1)
            fig.update_yaxes(title_text="Power (W)", row=1, col=1)

            fig.add_trace(
                go.Bar(
                    x=['MPPT Loss', 'Inverter Loss'],
                    y=[power_data['mppt_loss'].mean(), power_data['inverter_loss'].mean()],
                    name='Average Losses', marker_color='#F44336'
                ),
                row=1, col=2
            )
            fig.add_trace(
                go.Scatter(
                    x=power_data['timestamp'], y=power_data['panel_temp'],
                    name='Panel Temp (°C)', line=dict(color='#4CAF50')
                ),
                row=1, col=2, secondary_y=True
            )
            fig.update_yaxes(title_text="Loss (W)", row=1, col=2, secondary_y=False)
            fig.update_yaxes(title_text="Temperature (°C)", row=1, col=2, secondary_y=True)
            fig.update_xaxes(title_text="Time", row=1, col=2)

            power_data['hour'] = power_data['timestamp'].dt.hour
            hourly_power = power_data.groupby('hour')['dc_power'].mean()
            fig.add_trace(
                go.Scatter(
                    x=hourly_power.index, y=hourly_power.values,
                    name='Avg Power by Hour', fill='tozeroy', line=dict(color='#2196F3')
                ),
                row=2, col=1
            )
            fig.update_xaxes(title_text="Hour of Day", row=2, col=1)
            fig.update_yaxes(title_text="Power (W)", row=2, col=1)

            time_diff = power_data['timestamp'].diff().dt.total_seconds() / 3600
            time_diff.iloc[0] = 0
            energy = (power_data['dc_power'] * time_diff).cumsum() / 1000  # kWh
            fig.add_trace(
                go.Scatter(
                    x=power_data['timestamp'], y=energy,
                    name='Cumulative Energy (kWh)', line=dict(color=VISUALIZATION['route_color'])
                ),
                row=2, col=2
            )
            fig.update_xaxes(title_text="Time", row=2, col=2)
            fig.update_yaxes(title_text="Energy (kWh)", row=2, col=2)

            fig.update_layout(
                height=800, width=1200, title_text="Solar Power Generation Analysis",
                showlegend=True, template='plotly_white',
                font=dict(family=VISUALIZATION['font_family'], size=VISUALIZATION['label_size'])
            )

            fig.write_html(self.output_dir / 'power_generation_analysis.html')
            self.logger.info("Power generation plots saved")

        except Exception as e:
            self.logger.error(f"Error in power generation plot: {e}")

    def plot_energy_balance(self, energy_data: pd.DataFrame):
        """Create energy balance and battery state visualization."""
        try:
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Energy Production vs Consumption', 'Battery State of Charge'),
                vertical_spacing=0.15
            )

            fig.add_trace(
                go.Scatter(
                    x=energy_data['timestamp'], y=energy_data['energy_produced'],
                    name='Produced (Wh)', line=dict(color=VISUALIZATION['power_graph_color'])
                ),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(
                    x=energy_data['timestamp'], y=energy_data['energy_consumed'],
                    name='Consumed (Wh)', line=dict(color=VISUALIZATION['route_color'])
                ),
                row=1, col=1
            )
            fig.update_xaxes(title_text="Time", row=1, col=1)
            fig.update_yaxes(title_text="Energy (Wh)", row=1, col=1)

            fig.add_trace(
                go.Scatter(
                    x=energy_data['timestamp'], y=energy_data['battery_soc'] * 100,
                    name='SoC (%)', line=dict(color=VISUALIZATION['altitude_graph_color']),
                    fill='tozeroy'
                ),
                row=2, col=1
            )
            fig.update_xaxes(title_text="Time", row=2, col=1)
            fig.update_yaxes(title_text="Battery SoC (%)", row=2, col=1)

            fig.update_layout(
                height=800, width=1000, title_text="Energy Balance Analysis",
                showlegend=True, template='plotly_white',
                font=dict(family=VISUALIZATION['font_family'], size=VISUALIZATION['label_size'])
            )

            fig.write_html(self.output_dir / 'energy_balance_analysis.html')
            self.logger.info("Energy balance plots saved")

        except Exception as e:
            self.logger.error(f"Error in energy balance plot: {e}")

    def plot_flight_path_with_power(self, power_data: pd.DataFrame):
        """Create an interactive map with power overlay."""
        try:
            fig = go.Figure()
            fig.add_trace(go.Scattermapbox(
                lat=power_data['latitude'], lon=power_data['longitude'],
                mode='markers+lines',
                marker=dict(
                    size=10, color=power_data['dc_power'],
                    colorscale='Viridis', showscale=True,
                    colorbar=dict(title='Power (W)')
                ),
                text=[f"Time: {t}<br>Power: {p:.1f} W<br>Alt: {a:.1f} m" 
                      for t, p, a in zip(power_data['timestamp'], power_data['dc_power'], power_data['altitude_m'])],
                hoverinfo='text',
                name='Flight Path'
            ))

            fig.update_layout(
                mapbox=dict(
                    style=VISUALIZATION['map_style'],
                    zoom=3,
                    center=dict(lat=power_data['latitude'].mean(), lon=power_data['longitude'].mean())
                ),
                height=600, width=1000, title_text="Flight Path with Power Generation",
                font=dict(family=VISUALIZATION['font_family'], size=VISUALIZATION['label_size'])
            )

            fig.write_html(self.output_dir / 'flight_path_power.html')
            self.logger.info("Flight path map saved")

        except Exception as e:
            self.logger.error(f"Error in flight path plot: {e}")

    def plot_weather_data(self, weather_data: pd.DataFrame):
        """Visualize weather data along the route."""
        try:
            fig = make_subplots(
                rows=3, cols=1,
                subplot_titles=('Solar Irradiance', 'Temperature', 'Wind Speed'),
                vertical_spacing=0.1
            )

            for key, color in zip(['GHI', 'DNI', 'DHI'], ['#2196F3', '#FF9800', '#4CAF50']):
                fig.add_trace(
                    go.Scatter(
                        x=weather_data['timestamp'], y=weather_data[key],
                        name=key, line=dict(color=color)
                    ),
                    row=1, col=1
                )
            fig.update_yaxes(title_text="Irradiance (W/m²)", row=1, col=1)

            if 'temp' in weather_data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=weather_data['timestamp'], y=weather_data['temp'],
                        name='Temperature (°C)', line=dict(color='#F44336')
                    ),
                    row=2, col=1
                )
            fig.update_yaxes(title_text="Temperature (°C)", row=2, col=1)

            if 'wind_speed' in weather_data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=weather_data['timestamp'], y=weather_data['wind_speed'],
                        name='Wind Speed (km/h)', line=dict(color='#9C27B0')
                    ),
                    row=3, col=1
                )
            fig.update_yaxes(title_text="Wind Speed (km/h)", row=3, col=1)

            fig.update_layout(
                height=900, width=1000, title_text="Weather Conditions Along Route",
                showlegend=True, template='plotly_white',
                font=dict(family=VISUALIZATION['font_family'], size=VISUALIZATION['label_size'])
            )
            for i in range(1, 4):
                fig.update_xaxes(title_text="Time", row=i, col=1)

            fig.write_html(self.output_dir / 'weather_data_analysis.html')
            self.logger.info("Weather data plots saved")

        except Exception as e:
            self.logger.error(f"Error in weather data plot: {e}")

    def create_summary_report(self, power_data: pd.DataFrame, energy_data: pd.DataFrame, weather_data: pd.DataFrame):
        """Generate an HTML summary report with key statistics and visualizations."""
        try:
            total_energy = energy_data['total_energy_produced'].iloc[-1] / 1000  # kWh
            avg_power = power_data['dc_power'].mean()
            peak_power = power_data['dc_power'].max()
            avg_efficiency = (power_data['ac_power'] / power_data['dc_power'].replace(0, np.nan)).mean() * 100
            final_soc = energy_data['battery_soc'].iloc[-1] * 100
            avg_temp = weather_data['temp'].mean() if 'temp' in weather_data.columns else float('nan')
            max_wind = weather_data['wind_speed'].max() if 'wind_speed' in weather_data.columns else float('nan')

            html_content = f"""
            <html>
            <head>
                <title>Solar Airship Simulation Report</title>
                <style>
                    body {{ font-family: {VISUALIZATION['font_family']}; margin: 20px; }}
                    .stat-box {{ background-color: #f0f0f0; padding: 10px; margin: 10px; border-radius: 5px; }}
                    h1 {{ font-size: {VISUALIZATION['title_size']}px; }}
                    h2 {{ font-size: {VISUALIZATION['label_size']}px; }}
                </style>
            </head>
            <body>
                <h1>Solar Airship Simulation Report</h1>
                <h2>Summary Statistics</h2>
                <div class="stat-box">
                    <p>Total Energy Generated: {total_energy:.2f} kWh</p>
                    <p>Average Power Output: {avg_power:.1f} W</p>
                    <p>Peak Power Output: {peak_power:.1f} W</p>
                    <p>Average System Efficiency: {avg_efficiency:.1f}%</p>
                    <p>Final Battery SoC: {final_soc:.1f}%</p>
                    <p>Average Temperature: {avg_temp:.1f if not pd.isna(avg_temp) else 'N/A'} °C</p>
                    <p>Max Wind Speed: {max_wind:.1f if not pd.isna(max_wind) else 'N/A'} km/h</p>
                </div>
                <h2>Visualizations</h2>
                <iframe src="power_generation_analysis.html" width="100%" height="800px"></iframe>
                <iframe src="energy_balance_analysis.html" width="100%" height="800px"></iframe>
                <iframe src="flight_path_power.html" width="100%" height="600px"></iframe>
                <iframe src="weather_data_analysis.html" width="100%" height="900px"></iframe>
            </body>
            </html>
            """

            with open(self.output_dir / 'simulation_report.html', 'w') as f:
                f.write(html_content)
            self.logger.info("Summary report saved")

        except Exception as e:
            self.logger.error(f"Error in summary report: {e}")

def create_visualizations(power_data: pd.DataFrame, energy_data: pd.DataFrame, weather_data: pd.DataFrame, output_dir: str = str(PATHS['visualizations'])):
    """Create all visualizations from simulation results."""
    visualizer = SolarAirshipVisualizer(output_dir)
    visualizer.plot_power_generation(power_data)
    visualizer.plot_energy_balance(energy_data)
    visualizer.plot_flight_path_with_power(power_data)
    visualizer.plot_weather_data(weather_data)
    visualizer.create_summary_report(power_data, energy_data, weather_data)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    simulation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(PATHS['simulation_results']) / simulation_id
    try:
        power_data = pd.read_csv(results_dir / 'power_calculations.csv')
        energy_data = pd.read_csv(results_dir / 'energy_balance.csv')
        weather_data = pd.read_csv(results_dir / 'weather_data.csv')  # Updated path
        power_data['timestamp'] = pd.to_datetime(power_data['timestamp'])
        energy_data['timestamp'] = pd.to_datetime(energy_data['timestamp'])
        weather_data['timestamp'] = pd.to_datetime(weather_data['timestamp'])
        create_visualizations(power_data, energy_data, weather_data)
    except FileNotFoundError as e:
        logging.error(f"Required simulation files not found: {e}. Run the simulation first.")