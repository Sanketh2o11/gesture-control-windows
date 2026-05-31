# Hand Gesture Control for Windows

Control Spotify playback and Windows actions using hand gestures detected through your webcam.

## Gestures

| Gesture | Action |
|---|---|
| Open palm (1 hand) | Play |
| Open palm (both hands) | Pause |
| Peace sign ✌️ | Next track |
| Three fingers | Previous track |
| Thumbs up | Volume up |
| Thumbs down | Volume down |
| Both hands pointing, spread apart | Minimize all windows (Win+D) |

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Get Spotify API credentials

1. Go to https://developer.spotify.com/dashboard and log in.
2. Click **Create App**.
3. Set the **Redirect URI** to `http://localhost:8888/callback`.
4. Note your **Client ID** and **Client Secret**.

### 3. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and fill in your credentials.

### 4. Run

```bash
python gesture_control.py
```

On first run, a browser window opens for Spotify authorization. After granting access you'll be redirected — the app stores the token and won't ask again.

Press **q** to quit.

## Notes

- Spotify must be actively playing on a device (desktop app, web player, etc.) for playback controls to work.
- A 1.5-second cooldown prevents accidental repeated triggers.
- The webcam feed is mirrored so it feels like looking in a mirror.
