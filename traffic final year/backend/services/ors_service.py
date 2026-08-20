import os

import openrouteservice
from dotenv import load_dotenv

load_dotenv()

ORS_API_KEY = os.getenv("ORS_API_KEY")

if not ORS_API_KEY:
    raise RuntimeError("ORS_API_KEY is not configured in the .env file")

client = openrouteservice.Client(key=ORS_API_KEY)


def get_route(
    start_longitude: float,
    start_latitude: float,
    end_longitude: float,
    end_latitude: float,
):
    coordinates = [
        [start_longitude, start_latitude],
        [end_longitude, end_latitude],
    ]

    route = client.directions(
        coordinates=coordinates,
        profile="driving-car",
        format="geojson",
    )

    return route