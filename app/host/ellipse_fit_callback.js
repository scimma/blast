if (toolbar.active_drag !== draw_tool) {
    return
}
const data = freehand_source.data;
const i = data.xs.length - 1;
if (i < 0) return;

const xs = data.xs[i];
const ys = data.ys[i];
const points = xs.map((x, j) => [x, ys[j]]);

const csrfToken = getCookie('csrftoken');
let headers = new Headers({
    "X-CSRFToken": csrfToken,
    "Content-Type": "application/json",
});
fetch("/fit_ellipse", {
    method: "POST",
    headers: headers,
    body: JSON.stringify({points: points}),
})
.then(response => {
    if (!response.ok) {
        throw new Error(`Fit API returned HTTP ${response.status}`);
    }
    return response.json();
})
.then(result => {
    if (result.status !== "success") {
        console.warn("Failed to fit ellipse. Try again.")
        return null
    } else {
        if (toolbar.active_drag === draw_tool) {
            toolbar.active_drag = null;
        }
        const [cx, cy] = result.center;
        const majorTip = result.major_vertices[0];
        const minorTip = result.minor_vertices[0];
        
        const majorX = majorTip[0] - cx;
        const majorY = majorTip[1] - cy;
        const minorX = minorTip[0] - cx;
        const minorY = minorTip[1] - cy;
        
        const ellipseX = [];
        const ellipseY = [];
        const n = 200;
        
        for (let k = 0; k <= n; k++) {
            const t = 2 * Math.PI * k / n;
            ellipseX.push(cx + majorX * Math.cos(t) + minorX * Math.sin(t));
            ellipseY.push(cy + majorY * Math.cos(t) + minorY * Math.sin(t));
        }
        
        ellipse_source.data = {xs: [ellipseX], ys: [ellipseY]};
        
        showUpdateDialog({
            center: result.center,
            major_vertices: result.major_vertices,
            minor_vertices: result.minor_vertices,
            cutout_fits_path: cutout_fits_path,
            aperture_name: aperture_name,
            transient_name: transient_name,
        });
    }

    function showUpdateDialog(payload) {
        
        const dialogContainer = document.getElementById("aperture-edit-dialog");
        const updateButton = document.getElementById("aperture-edit-confirm");
        const cancelButton = document.getElementById("aperture-edit-cancel");
        const status = document.getElementById("aperture-edit-status");
        const questionText = document.getElementById("aperture-edit-question");
        
        // Avoid re-opening dialog if another callback fires.
        if (dialogContainer.classList.contains("d-flex")) return;

        dialogContainer.classList.add("d-flex");
        dialogContainer.classList.remove("d-none");
        
        function closeDialog() {
            dialogContainer.classList.add("d-none");
            dialogContainer.classList.remove("d-flex");
            ellipse_source.data = {xs: [], ys: []};
            if (toolbar.active_drag !== draw_tool) {
                toolbar.active_drag = draw_tool;
            }
        }

        cancelButton.onclick = closeDialog
        
        updateButton.onclick = async () => {
            updateButton.disabled = true;
            questionText.style.display = 'none';
            status.style.display = 'block';
            status.textContent = "Updating…";

            try {
                const response = await fetch("/update_global_aperture", {
                    method: "POST",
                    mode: "same-origin",
                    headers: {
                        "Content-Type": "application/json",
                        "X-CSRFToken": csrfToken,
                    },
                    body: JSON.stringify(payload),
                });

                if (!response.ok) {
                    throw new Error(`Request failed: HTTP ${response.status}`);
                } else {
                    closeDialog();
                    window.location.reload();
                }
            } catch (error) {
                status.textContent = `Update failed: ${error.message}`;
                updateButton.disabled = false;
            }
        }
    }
})
.catch(error => console.error("Ellipse fit failed:", error));

