# Your own test videos

**The car must be parked, engine off.** Never act these out while driving.

Put the phone on the dashboard facing you, sideways (landscape), so your face and chest
are visible. Film about 30 seconds each and put the files here with these names:

| File name | What to do |
|---|---|
| `normal_1` | belt on, look at the road, a few quick mirror checks |
| `drowsy_1` | close your eyes for 4 seconds, open them, repeat |
| `asleep_1` | close your eyes for 8 seconds, open them, repeat |
| `phone_1` | hold the phone in your hand and look at it |
| `phone_2` | hold the phone to your ear |
| `drinking_1` | drink from a cup or a bottle |
| `smoking_1` | hold a pen like a cigarette near your mouth (only if you do not smoke) |
| `distracted_1` | look at the road 10 s, then look to the side for 5 s, repeat |
| `noseatbelt_1` | belt off for the whole clip |

Copy the original files with a cable or AirDrop. WhatsApp and Messenger compress videos, and then
small things such as a phone are missed.

A second set at night or with sunglasses is very useful. Then run:

    .venv/bin/python tools/score_alerts.py own
