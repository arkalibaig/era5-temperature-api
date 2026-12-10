import joblib
import pandas as pd
from fastapi import FastAPI
from typing import Literal
from pydantic import BaseModel, Field, field_validator

class model_input(BaseModel):
    station: Literal['Chilas', 'Gilgit', 'Hunza', 'Khunjerab', 'Skardu']                                                  
    temperature_2m_max: float = Field( ge = -35 , le = 50)
    temperature_2m_min : float = Field( ge = -45 , le = 35)
    temperature_2m_mean : float = Field(ge = -40 , le =40)
    apparent_temperature_max: float = Field(ge = -40 , le = 50)
    apparent_temperature_min: float = Field(ge = -50 , le = 40)
    apparent_temperature_mean : float = Field(ge = -45 , le = 45)
    precipitation_sum: float = Field(ge = 0 , le = 100)
    rain_sum: float = Field(ge = 0 , le = 100)
    snowfall_sum: float = Field(ge = 0 , le = 60)
    #real limit is 24, training data goes to 72.8
    precipitation_hours: float = Field(ge = 0 , le = 75)
    wind_speed_10m_max : float = Field(ge = 0 , le = 30)
    wind_speed_10m_mean : float = Field(ge = 0 , le = 20)
    wind_gusts_10m_max: float = Field(ge = 0 , le = 120)
    wind_direction_10m_dominant: float = Field(ge = 0 , le = 360)
    shortwave_radiation_sum: float = Field(ge = 0 , le = 40)
    #126 rows out of about 64,000, the correction offset can push bounded columns outside their physical range.
    cloud_cover_mean: float = Field(ge=-20, le=110)
    weather_code: Literal[71, 73,  1,  2,  3, 75,  0, 51, 53, 55, 61, 63, 65]
    month: Literal[ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12]
    mean_1d_ago: float = Field(ge = -40 , le = 40)
    mean_3d_ago: float = Field(ge = -40 , le = 40)
    
    @field_validator('station' , mode = 'before')
    @classmethod
    def clean_text(cls, v):
        if isinstance(v , str):
            return v.strip().title()
        else:
            return v


app = FastAPI(title = 'weather_api')
model = joblib.load('temp_change_model_gb.joblib')

@app.post('/predict')
def predict( data : model_input):
    row = pd.DataFrame([data.model_dump()])
    #calculating change 
    row['change_1d']=  row['temperature_2m_mean'] - row['mean_1d_ago']
    row['change_3d'] = row['temperature_2m_mean'] - row['mean_3d_ago']
    row = row.drop(columns = ['mean_1d_ago' , 'mean_3d_ago'])
    row = row[model.feature_names_in_]
    pred = model.predict(row)[0]
    return {
    "predicted_temperature": round(
        float(data.temperature_2m_mean + pred), 2
    ),
    "Month": data.month,
    "Station": data.station
}
    
