import json
from datetime import datetime, timezone
from time import sleep


def get_timestamp():
    """Retourne la date actuelle au format UTC."""
    return datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    ).replace("+00:00", "Z")

def create_cam(station_id, latitude, longitude, speed_kmh, heading):
    """Génère un message CAM simplifié."""

    speed_ms = speed_kmh / 3.6

    cam_message = {
        "message_type": "CAM",
        "station_id": station_id,
        "timestamp": get_timestamp(),
        "position": {
            "latitude": latitude,
            "longitude": longitude
        },
        "speed": round(speed_ms, 2),
        "heading": heading
    }

    return cam_message

def create_denm(
    station_id,
    action_id,
    event_type,
    latitude,
    longitude,
    severity,
    validity_duration
):
    """Génère un message DENM simplifié."""

    denm_message = {
        "message_type": "DENM",
        "station_id": station_id,
        "action_id": action_id,
        "timestamp": get_timestamp(),
        "event": {
            "type": event_type,
            "latitude": latitude,
            "longitude": longitude
        },
        "severity": severity,
        "validity_duration": validity_duration
    }

    return denm_message

def display_message(message):
    """Affiche un message sous format JSON."""

    print(json.dumps(message, indent=4, ensure_ascii=False))


def simulate_scenario():
    """Simule le déplacement d'un véhicule et un événement V2X."""

    # État initial du véhicule
    station_id = "VEHICLE_001"
    latitude = 36.8065
    longitude = 10.1815
    speed_kmh = 30
    heading = 90

    print("\n========== START V2X SIMULATION ==========")

    # Simulation de 5 étapes
    for step in range(1, 6):

        print(f"\n========== STEP {step} ==========")

        # Faire évoluer la vitesse
        speed_kmh += 2

        # Simuler un déplacement vers l'Est
        longitude = round(longitude + 0.0001, 6)

        # Générer le message CAM
        cam = create_cam(
            station_id=station_id,
            latitude=latitude,
            longitude=longitude,
            speed_kmh=speed_kmh,
            heading=heading
        )

        print("\n--- CAM MESSAGE ---")
        display_message(cam)

        # Déclencher un accident à la troisième étape
        if step == 3:

            print("\n!!! ACCIDENT DETECTED !!!")

            denm = create_denm(
                station_id=station_id,
                action_id=1025,
                event_type="ACCIDENT",
                latitude=latitude,
                longitude=longitude,
                severity="HIGH",
                validity_duration=300
            )

            print("\n--- DENM MESSAGE ---")
            display_message(denm)
        sleep(1)

if __name__ == "__main__":
    simulate_scenario()

