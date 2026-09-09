require([
    "esri/Map",
    "esri/views/MapView",
    "esri/Graphic",
    "esri/layers/GraphicsLayer",
    "esri/geometry/Polygon",
    "esri/geometry/Point",
    "esri/layers/FeatureLayer"
], function(
    Map,
    MapView,
    Graphic,
    GraphicsLayer,
    Polygon,
    Point,
    FeatureLayer
) {

    // =========================
    // MAP SETUP
    // =========================
    const map = new Map({ basemap: "satellite" });

    const view = new MapView({
        container: "map",
        map: map,
        center: [80.227415, 21.85011], 
        zoom: 16, 
        constraints: {
            minZoom: 14, 
            maxZoom: 19,
            geometry: {
                type: "extent",
                xmin: 80.22367, 
                ymin: 21.84563, 
                xmax: 80.23116, 
                ymax: 21.85459, 
                spatialReference: { wkid: 4326 }
            }
        }
    });

    // =========================
    // LOCK MAP MOVEMENT
    // =========================
    view.on("drag", (event) => event.stopPropagation()); 
    view.on("mouse-wheel", (event) => event.stopPropagation()); 
    view.on("double-click", (event) => event.stopPropagation()); 
    view.on("key-down", (event) => {
        const lockedKeys = ["+", "-", "Shift", "_", "=", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"];
        if (lockedKeys.includes(event.key)) {
            event.stopPropagation();
        }
    });

    // =========================
    // PERMANENT LOCATION LABEL
    // =========================
    const labelLayer = new GraphicsLayer();
    map.add(labelLayer);

    const mineLabel = new Graphic({
        geometry: new Point({
            longitude: 80.227415,
            latitude: 21.85011
        }),
        symbol: {
            type: "text",
            color: "white",
            haloColor: "black",
            haloSize: "2px",
            text: "Bharveli Manganese Mine\nBalaghat, MP",
            font: {
                size: 14,
                weight: "bold",
                family: "sans-serif"
            },
            yoffset: -40 // Pushes the text slightly down so it doesn't block the center
        }
    });
    labelLayer.add(mineLabel);

    // =========================
    // STATE VARIABLES & LAYERS
    // =========================
    let selecting = false;
    let points = [];
    let selectedGraphic = null;
    let heatmapFeatureLayer = null; 

    const graphicsLayer = new GraphicsLayer();
    map.add(graphicsLayer);

    // =========================
    // SELECT AREA BUTTON
    // =========================
    document.getElementById("selectBtn").onclick = function() {
        selecting = true;
        points = [];
        selectedGraphic = null;
        graphicsLayer.removeAll();
        removeHeatmapLayer();
        view.popup.close();

        document.getElementById("analyzeBtn").disabled = true;
        document.getElementById("instruction").innerHTML = "<b>Selecting Area</b><br>Click exactly 4 points on the satellite map.";
        document.getElementById("areaInfo").innerHTML = "Points selected: 0 / 4";
        document.getElementById("prediction").innerHTML = "Waiting for 4 points...";
    };

    // =========================
    // MAP CLICK HANDLER
    // =========================
    view.on("click", function(event) {
        if (!selecting || points.length >= 4) return;

        points.push([event.mapPoint.longitude, event.mapPoint.latitude]);

        const pointGraphic = new Graphic({
            geometry: event.mapPoint,
            symbol: {
                type: "simple-marker",
                color: "red",
                size: 10,
                outline: { color: "white", width: 2 }
            }
        });

        graphicsLayer.add(pointGraphic);
        document.getElementById("areaInfo").innerHTML = "Points selected: " + points.length + " / 4";

        if (points.length === 4) {
            selecting = false;
            selectedGraphic = new Graphic({
                geometry: createSelectedPolygon(),
                symbol: {
                    type: "simple-fill",
                    color: [255, 255, 0, 0.05],
                    outline: { color: [255, 255, 0, 1], width: 2 }
                }
            });

            graphicsLayer.add(selectedGraphic);
            document.getElementById("analyzeBtn").disabled = false;
            document.getElementById("instruction").innerHTML = "<b>Area Selected!</b><br>Click Analyze Area.";
            document.getElementById("areaInfo").innerHTML = "<b>4 points selected.</b><br>Area is ready for analysis.";
            document.getElementById("prediction").innerHTML = "Ready to analyze.";
        }
    });

    // =========================
    // HELPER FUNCTIONS
    // =========================
    function createSelectedPolygon() {
        return new Polygon({
            rings: [[points[0], points[1], points[2], points[3], points[0]]],
            spatialReference: { wkid: 4326 }
        });
    }

    function isPointInsidePolygon(x, y, polygonPoints) {
        let inside = false;
        for (let i = 0, j = polygonPoints.length - 1; i < polygonPoints.length; j = i++) {
            const xi = polygonPoints[i][0], yi = polygonPoints[i][1];
            const xj = polygonPoints[j][0], yj = polygonPoints[j][1];
            const intersect = ((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi);
            if (intersect) inside = !inside;
        }
        return inside;
    }

    function removeHeatmapLayer() {
        if (heatmapFeatureLayer) {
            map.remove(heatmapFeatureLayer);
            heatmapFeatureLayer = null;
        }
    }

    // =========================
    // ANALYZE BUTTON (LIVE API)
    // =========================
    document.getElementById("analyzeBtn").onclick = async function() {
        if (points.length !== 4) return;
        document.getElementById("prediction").innerHTML = "Analyzing region... Please wait.";
        view.popup.close();

        const bounds = {
            min_lng: Math.min(...points.map(p => p[0])), max_lng: Math.max(...points.map(p => p[0])),
            min_lat: Math.min(...points.map(p => p[1])), max_lat: Math.max(...points.map(p => p[1]))
        };

        try {
            const response = await fetch("http://localhost:8000/api/v1/analyze-region", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ ...bounds, rainfall_mm: 850.0, mining_activity: 65.0 })
            });

            const data = await response.json();
            if (data.error) {
                document.getElementById("prediction").innerHTML = `<b>Error:</b> ${data.error}`;
                return;
            }

            removeHeatmapLayer();

            const features = [];
            data.heatmap_points.forEach((pt, index) => {
                if (isPointInsidePolygon(pt.longitude, pt.latitude, points)) {
                    features.push(new Graphic({
                        geometry: new Point({ longitude: pt.longitude, latitude: pt.latitude }),
                        attributes: {
                            ObjectID: index,
                            Weight: pt.Prob * 100 
                        }
                    }));
                }
            });

            const renderer = {
                type: "heatmap",
                field: "Weight", 
                colorStops: [
                    { ratio: 0, color: "rgba(0, 0, 255, 0)" },       
                    { ratio: 0.15, color: "rgba(0, 100, 255, 0.6)" }, 
                    { ratio: 0.40, color: "rgba(0, 255, 0, 0.8)" },   
                    { ratio: 0.70, color: "rgba(255, 255, 0, 0.9)" }, 
                    { ratio: 1.0, color: "rgba(255, 0, 0, 1)" }       
                ],
                radius: 40 
            };

            heatmapFeatureLayer = new FeatureLayer({
                source: features,
                objectIdField: "ObjectID",
                fields: [{ name: "ObjectID", type: "oid" }, { name: "Weight", type: "double" }],
                renderer: renderer,
                opacity: 0.9 
            });

            map.add(heatmapFeatureLayer);

            const summary = data.region_summary;
            const summaryHTML = 
                `🔴 <b>Predicted Ore:</b> ${summary.predicted_ore} tonnes<br><br>` +
                `🟠 <b>Viable Points:</b> ${summary.viable_ore_points}<br><br>` +
                `🟡 <b>Missing:</b> ${summary.missing_tonnes} tonnes<br><br>` +
                `🟢 <b>Reason:</b> ${summary.primary_reason}<br><br>` +
                `🔵 <b>Action:</b> ${summary.recommended_action}`;

            document.getElementById("prediction").innerHTML = `<b>AI Prediction Results</b><br><br>${summaryHTML}`;

            view.popup.open({
                title: "Prediction Summary",
                content: summaryHTML,
                location: selectedGraphic.geometry.extent.center
            });

        } catch (error) {
            console.error("API Error:", error);
            document.getElementById("prediction").innerHTML = "<b>Error connecting to backend.</b>";
        }
    };

    // =========================
    // CLEAR BUTTON
    // =========================
    document.getElementById("clearBtn").onclick = function() {
        selecting = false;
        points = [];
        selectedGraphic = null;
        graphicsLayer.removeAll();
        removeHeatmapLayer();
        view.popup.close();
        
        document.getElementById("analyzeBtn").disabled = true;
        document.getElementById("instruction").innerHTML = 'Click "Select Area", then click 4 points on the map.';
        document.getElementById("areaInfo").innerHTML = "No area selected yet.";
        document.getElementById("prediction").innerHTML = "AI prediction will appear here.";
    };
});