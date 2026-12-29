u 取晶粒体 + 距离变换找种子 + 分水岭分开粘连（经典最强的那一类）。"""
    g = skcolor.rgb2gray(rgb)
    body = g > filters.threshold_otsu(g)
    body = morphology.remove_small_objects(body, min_px)
    body = morphology.remove_small_holes(body, min_px)
    dist = ndi.distance_transform_edt(body)
    md = max(4, int(seed_mult * 2 * np.sqrt(min_px / np.pi)))
    coords = peak_local_max(dist, min_distance=md, labels=body, exclude_border=False)
    markers = np.zeros(dist.shape, dtype=np.int32)
    for i, (y, x) in enumerate(coords, start=1):
        markers[y, x] = i
    lab = segmentation.watershed(-dist, markers, mask=body)
    return _drop_small(lab.astype(np.int32), min_px)
