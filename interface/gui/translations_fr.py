"""French texts of the interface: English text -> French text (see i18n.py).

Keys are the exact English texts given to tr(), including the "&" of the
keyboard mnemonics and the {fields} of the templates, which the French text
must keep (test/interface/test_i18n.py checks both).
"""

FRENCH = {
    # --- Menus and actions -----------------------------------------------------------
    "&File": "&Fichier",
    "&New project…": "&Nouveau projet…",
    "&Open project…": "&Ouvrir un projet…",
    "&Import mesh…": "&Importer un maillage…",
    "&Export image…": "&Exporter une image…",
    "&Copy image": "&Copier l'image",
    "&Quit": "&Quitter",
    "&Simulation": "&Simulation",
    "&Add port…": "&Ajouter un port…",
    "&Edit port…": "Modifi&er le port…",
    "&Remove port": "Supp&rimer le port",
    "&Study settings…": "Paramètres de l'é&tude…",
    "&Run": "&Lancer",
    "S&top": "Arrê&ter",
    "&View": "&Affichage",
    "Standard &views": "&Vues standard",
    "&Fit to window": "A&juster à la fenêtre",
    "&Orthographic projection": "Projection &orthographique",
    "Show mesh &edges": "Afficher les &arêtes du maillage",
    "&Theme": "&Thème",
    "&Language": "&Langue",
    "Views": "Vues",
    "Fit to window (F)": "Ajuster à la fenêtre (F)",
    "Orthographic projection (O): no perspective":
        "Projection orthographique (O) : sans perspective",
    "{view} view ({key})": "Vue : {view} ({key})",

    # Standard views (interface/gui/mesh_view.py, STANDARD_VIEWS)
    "Isometric": "Isométrique",
    "Front": "Face",
    "Top": "Dessus",
    "Right": "Droite",
    "Rear": "Arrière",
    "Bottom": "Dessous",
    "Left": "Gauche",

    # Colour maps (mesh_view.py, COLORMAPS)
    "HarmoLab": "HarmoLab",
    "Viridis": "Viridis",
    "Turbo": "Turbo",
    "Jet": "Jet",

    # Themes (theme.py, THEMES)
    "Light": "Clair",
    "Dark": "Sombre",

    # --- Panels, tree, console ---------------------------------------------------------
    "Project": "Projet",
    "Properties": "Propriétés",
    "Console": "Console",
    "Property": "Propriété",
    "Value": "Valeur",
    "Geometry": "Géométrie",
    "Mesh": "Maillage",
    "Ports": "Ports",
    "Studies": "Études",
    "Results": "Résultats",
    "Warning: ": "Attention : ",
    "Error: ": "Erreur : ",
    "{name} (no feed edge)": "{name} (aucune arête d'alimentation)",
    "Radiation at {frequency}": "Rayonnement à {frequency}",
    "Run {run}": "Calcul {run}",
    "Run {run} (outdated)": "Calcul {run} (périmé)",
    "Computed on another mesh": "Calculé sur un autre maillage",

    # --- Status bar and console messages -------------------------------------------------
    "Ready.": "Prêt.",
    "No project — File > New project… or Open project…":
        "Aucun projet — Fichier > Nouveau projet… ou Ouvrir un projet…",
    "No mesh in this project — File > Import mesh…":
        "Aucun maillage dans ce projet — Fichier > Importer un maillage…",
    "Opened with warnings — see the console": "Ouvert avec des avertissements — voir la console",
    "Language: {name}.": "Langue : {name}.",
    "Theme: {name}.": "Thème : {name}.",
    "Created project '{name}' in {path}": "Projet « {name} » créé dans {path}",
    "Opening project {path} …": "Ouverture du projet {path} …",
    "Project '{name}' ({path})": "Projet « {name} » ({path})",
    "The project is in format {version}: it will be written in the current format at the "
    "next change.":
        "Le projet est au format {version} : il sera écrit au format actuel à la prochaine "
        "modification.",
    "Importing {path} …": "Import de {path} …",
    "Mesh of the project: {path}": "Maillage du projet : {path}",
    "{file} — {triangles} triangles, {nodes} nodes": "{file} — {triangles} triangles, {nodes} nœuds",
    "Loaded {triangles} triangles, {nodes} nodes, {surfaces} surface(s).":
        "Chargé : {triangles} triangles, {nodes} nœuds, {surfaces} surface(s).",
    "Last result: run {run}.": "Dernier résultat : calcul {run}.",
    "Last result: run {run} (outdated: the project changed since).":
        "Dernier résultat : calcul {run} (périmé : le projet a changé depuis).",
    "Added port '{name}' (feed edge #{edge}).": "Port « {name} » ajouté (arête d'alimentation n° {edge}).",
    "Changed port '{name}' (feed edge #{edge}).": "Port « {name} » modifié (arête d'alimentation n° {edge}).",
    "Removed port '{name}'.": "Port « {name} » supprimé.",
    "Port '{name}' finds no feed edge on this mesh: {reason}":
        "Le port « {name} » ne trouve aucune arête d'alimentation sur ce maillage : {reason}",
    "Study: radiation at {frequency}, Z0 = {z0} Ω.": "Étude : rayonnement à {frequency}, Z0 = {z0} Ω.",
    "Run {run}: radiation at {frequency}, {ports} port(s), {unknowns} unknowns …":
        "Calcul {run} : rayonnement à {frequency}, {ports} port(s), {unknowns} inconnues …",
    "Running {run} … (Simulation > Stop to cancel)":
        "Calcul {run} en cours … (Simulation > Arrêter pour l'annuler)",
    "Stopping the run …": "Arrêt du calcul …",
    "Run {run} stopped.": "Calcul {run} arrêté.",
    "Run {run} completed": "Calcul {run} terminé",
    "Port '{name}': Z_in = {z}, S11 = {s11} dB, P_in = {power} W":
        "Port « {name} » : Z_in = {z}, S11 = {s11} dB, P_in = {power} W",
    "Image exported: {path}": "Image exportée : {path}",
    "Image of the view copied to the clipboard": "Image de la vue copiée dans le presse-papiers",
    "The solver cannot build the RWG edges of this mesh: {reason}":
        "Le solveur ne peut pas construire les arêtes RWG de ce maillage : {reason}",

    # --- Dialog titles and error messages ------------------------------------------------
    "New project — choose an empty folder (or create one)":
        "Nouveau projet — choisir un dossier vide (ou en créer un)",
    "New project": "Nouveau projet",
    "Project name:": "Nom du projet :",
    "Open project — choose its folder": "Ouvrir un projet — choisir son dossier",
    "Import mesh": "Importer un maillage",
    "Gmsh mesh (*.msh);;All files (*)": "Maillage Gmsh (*.msh);;Tous les fichiers (*)",
    "New project failed": "Échec de la création du projet",
    "Open project failed": "Échec de l'ouverture du projet",
    "A simulation is running: stop it first.": "Un calcul est en cours : arrêtez-le d'abord.",
    "Import failed": "Échec de l'import",
    "Open or create a project first.": "Ouvrez ou créez d'abord un projet.",
    "Port not saved": "Port non enregistré",
    "Port not removed": "Port non supprimé",
    "Remove port": "Supprimer le port",
    "Remove the port '{name}'?": "Supprimer le port « {name} » ?",
    "Study not saved": "Étude non enregistrée",
    "Run not started": "Calcul non lancé",
    "The RWG edges of the mesh could not be built.":
        "Les arêtes RWG du maillage n'ont pas pu être construites.",
    "the RWG edges of the mesh could not be built":
        "les arêtes RWG du maillage n'ont pas pu être construites",
    "The solver process could not start ({python}).":
        "Le processus du solveur n'a pas pu démarrer ({python}).",
    "Run failed": "Échec du calcul",
    "the solver process ended with code {code}": "le processus du solveur s'est terminé avec le code {code}",
    "Run {run}: {reason} (see {log})": "Calcul {run} : {reason} (voir {log})",
    "Export failed": "Échec de l'export",
    "Simulation running": "Calcul en cours",
    "A simulation is running. Stop it and quit?": "Un calcul est en cours. L'arrêter et quitter ?",

    # --- Properties ------------------------------------------------------------------------
    "File": "Fichier",
    "Nodes": "Nœuds",
    "Triangles": "Triangles",
    "Surfaces": "Surfaces",
    "RWG unknowns": "Inconnues RWG",
    "Size x × y × z": "Dimensions x × y × z",
    "Edge length min / max": "Longueur d'arête min / max",
    "Name": "Nom",
    "Type": "Type",
    "Delta gap on one RWG edge": "Delta gap sur une arête RWG",
    "Point": "Point",
    "Current direction": "Sens du courant",
    "Voltage": "Tension",
    "Feed edge": "Arête d'alimentation",
    "Edge middle": "Milieu de l'arête",
    "none: {reason}": "aucune : {reason}",
    "#{edge}, length {length}": "n° {edge}, longueur {length}",
    "Study": "Étude",
    "not set up — Simulation > Study settings…":
        "non définie — Simulation > Paramètres de l'étude…",
    "Radiation, one frequency": "Rayonnement, une fréquence",
    "Frequency": "Fréquence",
    "Wavelength λ": "Longueur d'onde λ",
    "Reference impedance Z0": "Impédance de référence Z0",
    "Longest mesh edge": "Plus longue arête du maillage",
    " (coarser than λ/10)": " (plus grossier que λ/10)",
    "Run": "Calcul",
    "State": "État",
    "completed": "terminé",
    "outdated: the mesh, ports or study changed since this run":
        "périmé : le maillage, les ports ou l'étude ont changé depuis ce calcul",
    "Duration": "Durée",
    "Solver": "Solveur",
    "(commit {commit})": "(commit {commit})",
    "(commit {commit}, with uncommitted changes)": "(commit {commit}, avec des modifications non commitées)",
    "Folder": "Dossier",

    # --- Results (interface/gui/results.py) and their tool bar -------------------------------
    "Result": "Résultat",
    "Surface current |J|": "Courant surfacique |J|",
    "Colour map": "Palette",
    "Scale": "Échelle",
    "Linear": "Linéaire",
    "dB": "dB",
    "Dynamic range": "Dynamique",
    "Range": "Plage",
    "Automatic": "Automatique",
    "Fixed": "Fixe",
    "Min": "Min",
    "Max": "Max",
    "Smooth": "Lissé",
    "Colour bar": "Barre de couleurs",
    "Quantity": "Grandeur",
    "Surface current density |J| (peak), per triangle":
        "Densité de courant surfacique |J| (crête), par triangle",
    "Maximum": "Maximum",
    "Minimum": "Minimum",
    "Mean": "Moyenne",
    "Location of the maximum": "Position du maximum",
    # Far field
    "Far-field pattern (3D)": "Diagramme de rayonnement (3D)",
    "Far-field cuts (polar)": "Coupes du diagramme (polaire)",
    "Polarisation": "Polarisation",
    "Directivity": "Directivité",
    "Gain": "Gain",
    "Realized gain": "Gain réalisé",
    "Total": "Totale",
    "Theta component": "Composante θ",
    "Phi component": "Composante φ",
    "RHCP": "RHCP",
    "LHCP": "LHCP",
    "Size": "Taille",
    "Opacity": "Opacité",
    "Antenna": "Antenne",
    "Cut": "Coupe",
    "φ = 0° (xz plane)": "φ = 0° (plan xz)",
    "φ = 90° (yz plane)": "φ = 90° (plan yz)",
    "θ = 90° (xy plane)": "θ = 90° (plan xy)",
    "Theta and phi": "θ et φ",
    "Radiated power P_rad": "Puissance rayonnée P_rad",
    "Accepted power P_in": "Puissance acceptée P_in",
    "P_rad / P_in": "P_rad / P_in",
    "Maximum directivity": "Directivité maximale",
    "{value} at θ = {theta}°, φ = {phi}°": "{value} à θ = {theta}°, φ = {phi}°",
    "Maximum gain": "Gain maximal",
    "Maximum realized gain": "Gain réalisé maximal",
    "Main lobe": "Lobe principal",
    "{value} at {angle}°": "{value} à {angle}°",
    "Angular width (-3 dB)": "Ouverture (-3 dB)",
    "Main lobe {value} at {angle}°": "Lobe principal {value} à {angle}°",
    ", -3 dB width {width}°": ", ouverture à -3 dB {width}°",
    "linear": "linéaire",
    "angle θ from +z": "angle θ depuis +z",
    "angle φ from +x": "angle φ depuis +x",

    # --- Port dialog ---------------------------------------------------------------------
    "Add port": "Ajouter un port",
    "Edit port": "Modifier le port",
    "Point x, y, z ({unit})": "Point x, y, z ({unit})",
    "Voltage (peak)": "Tension (crête)",
    "Phase": "Phase",
    "Other…": "Autre…",
    "The solver feeds the mesh edge nearest to the point among the edges lying across the "
    "current direction (delta gap on one RWG edge).":
        "Le solveur alimente l'arête du maillage la plus proche du point parmi les arêtes "
        "qui traversent le sens du courant (delta gap sur une arête RWG).",
    "Give the port a name.": "Donnez un nom au port.",
    "Another port is already named '{name}'.": "Un autre port s'appelle déjà « {name} ».",
    "The current direction must not be the zero vector.":
        "Le sens du courant ne doit pas être le vecteur nul.",
    "No feed edge: {reason}": "Aucune arête d'alimentation : {reason}",
    "✓ Feed edge #{edge}: length {length}, middle ({middle}) {unit}.":
        "✓ Arête d'alimentation n° {edge} : longueur {length}, milieu ({middle}) {unit}.",

    # --- Study dialog ----------------------------------------------------------------------
    "Study — radiation at one frequency": "Étude — rayonnement à une fréquence",
    "Reference impedance Z0 (for S11)": "Impédance de référence Z0 (pour S11)",
    "; longest mesh edge = λ/{ratio}": " ; plus longue arête du maillage = λ/{ratio}",
    " — coarser than λ/10: the result may be inaccurate, refine the mesh.":
        " — plus grossier que λ/10 : le résultat peut être imprécis, raffinez le maillage.",

    # --- Export dialog ---------------------------------------------------------------------
    "Export image": "Exporter une image",
    "Browse…": "Parcourir…",
    "Format": "Format",
    "Scale (PNG)": "Échelle (PNG)",
    "Background": "Fond",
    "Show": "Afficher",
    "Orientation axes": "Axes d'orientation",
    "Port names": "Noms des ports",
    "Export": "Exporter",
    "vector: size of the view": "vectoriel : taille de la vue",
    "Choose a file.": "Choisissez un fichier.",
    "The file must end with {suffixes}.": "Le fichier doit se terminer par {suffixes}.",
    "A transparent background is only possible in PNG.":
        "Un fond transparent n'est possible qu'en PNG.",
    "{file} already exists in {folder}.\nReplace it?":
        "{file} existe déjà dans {folder}.\nLe remplacer ?",
    # Formats and backgrounds (dialogs.py, EXPORT_FORMATS, EXPORT_BACKGROUNDS)
    "PNG image": "Image PNG",
    "SVG (vector text and lines)": "SVG (texte et traits vectoriels)",
    "PDF (vector text and lines)": "PDF (texte et traits vectoriels)",
    "EPS (vector text and lines)": "EPS (texte et traits vectoriels)",
    "White (for a paper)": "Blanc (pour un article)",
    "As in the window": "Comme dans la fenêtre",
    "Transparent (PNG only)": "Transparent (PNG uniquement)",
}
