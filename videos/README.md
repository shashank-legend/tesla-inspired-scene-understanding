# Dashcam videos

Any `.mp4 / .mov / .avi / .mkv / .webm` file in this folder appears in the dashboard's source
dropdown. Camera settings per video live in `presets.json`.

## Included clips and credits (keep these credits in your report / LinkedIn post)

| File | What it shows | Source | Licence |
|---|---|---|---|
| `udacity_project_video.mp4` | Highway, clear lanes, cars ahead and right | Udacity, [CarND-Vehicle-Detection](https://github.com/udacity/CarND-Vehicle-Detection) | MIT (repository licence) |
| `udacity_challenge_video.mp4` | Highway, shadows, concrete barrier, overpass | Udacity, [CarND-Advanced-Lane-Lines](https://github.com/udacity/CarND-Advanced-Lane-Lines) | MIT (repository licence) |
| `city_urban_dashcam.webm` | City driving, parked cars, pedestrians | Wikimedia Commons, [Dashcam Recording (urban)](https://commons.wikimedia.org/wiki/File:Dashcam_Recording_(urban).ogv) (480p transcode) | CC0 (public domain) |
| `oldenburg_bridge_dashcam.webm` | Narrow bridge, cyclists, traffic lights | Wikimedia Commons, [Cäcilienbrücke Oldenburg (Dashcam)](https://commons.wikimedia.org/wiki/File:C%C3%A4cilienbr%C3%BCcke_Oldenburg_(Dashcam).webm) | CC BY-SA 4.0 (**attribution required**) |

### Indian road clips (all from Wikimedia Commons, 480p transcodes, **attribution required**)

| File | What it shows (India-specific feature it demonstrates) | Author | Licence |
|---|---|---|---|
| `india_bengal_bazaar.webm` | Bazaar road, pedestrians on the carriageway, no markings → **virtual lane, narrow gap, chaos index** | Biswarup Ganguly ([source](https://commons.wikimedia.org/wiki/File:Narayantala_Bazaar_Area_-_Basanti-Malancha_Highway_-_SH_3_-_Kultali_-_South_24_Parganas_2016-07-10_4670.ogv)) | CC BY-SA 3.0 |
| `india_bengal_highway.webm` | Rural state highway SH-3, pedestrians and cycles on the road | Biswarup Ganguly ([source](https://commons.wikimedia.org/wiki/File:Basanti-Malancha_Highway_-_SH_3_-_Shibganj_-_South_24_Parganas_2016-07-10_4726.ogv)) | CC BY-SA 3.0 |
| `india_delhi_stray_cattle.webm` | Cows crossing a Delhi road → **stray-cattle hazard** | Fowler&fowler ([source](https://commons.wikimedia.org/wiki/File:Stray_Cattle_in_Lutyens_Delhi.webm)) | CC BY-SA 3.0 |
| `india_hyderabad_two_wheelers.webm` | Two-wheeler swarm with autos at a junction → **rider fusion, triple riding, squeeze alerts** | Oleg Yunakov ([source](https://commons.wikimedia.org/wiki/File:Traffic_in_Hyderabad.webm)) | CC BY-SA 4.0 |
| `india_kalimpong_ghat_fog.webm` | Ghat road near Kalimpong in real fog → pair with **Fog** mode | Kyoayako ([source](https://commons.wikimedia.org/wiki/File:Into_the_mist,_above_the_clouds_towards_Kaffer,_Kalimpong_from_Siliguri.webm)) | CC BY-SA 4.0 |

Note: the Hyderabad clip is filmed from a two-wheeler stopped in the jam, not a dashcam,
so distances there are rough; it's included for the rider/two-wheeler features.

Best demo clips: the two Udacity highway videos (lane detection + self-calibration work best
on clearly painted lanes). The city clips show pedestrians and cyclists but have weak lane
markings, so they fall back to the preset horizon.

## Adding your own

Forward-facing camera, roughly level, daytime with traffic. Then add an entry to
`presets.json`: `hfov_deg` (most dashcams 80–110°, phones ~65°), `height_m`,
`horizon_ratio` (where the road meets the sky, 0 = top), `bottom_crop` (where the bonnet /
overlay text starts). The thin cyan line on the camera feed is the horizon in use.
