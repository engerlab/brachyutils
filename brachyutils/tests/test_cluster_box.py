from glob import glob
from pathlib import Path
from time import time
import numpy as np
from trimesh import Trimesh

from brachyutils.geometry.phantom_utils import BrachyPhantom
from brachyutils.geometry.catheter_utils.config_cathgen import Config_Catheter_Rotation
from brachyutils.geometry.catheter_utils.catheter_cluster_box_utils import (
    segment_lines_to_ply, decision_planes_to_ply)
from brachyutils.geometry.catheter_utils.catheter_cluster_box import ClusterBox

def get_test_structure_meshes():
    dir_dicom = Path("data_test/prostate-glen-p1-dcm")
    outdir = "data_test/test_export_plan/prostate/line_connectors_from_contours"
    pth_struct = list(dir_dicom.glob("RS*.dcm"))[0]
    phant:BrachyPhantom = BrachyPhantom(
        dir_dicom=dir_dicom,
        pth_structures_file=pth_struct)
    mesh_dict = phant.get_structure_mask(
        query_structure_list=["CTV", "urethra", "rectum"],
        # query_structure_list=["CTV", "urethra"],
        mask_type=Trimesh, strict_name_match=False)
    return mesh_dict

def test_obb_planes(return_planes=False):
    from brachyutils.geometry.catheter_utils.catheter_cluster_box_utils import obb_planes
    outdir = "data_test/test_export_plan/prostate/line_connectors_from_contours"

    mesh_dict = get_test_structure_meshes()
    decision_plane_dict = obb_planes(
    meshes = mesh_dict,
    margin_mm = 5,
    box_rotation_deg = 14,
    num_planes = 2,
    )
    decision_planes_to_ply(
    out_ply_dir = outdir, 
    decision_plane_dict = decision_plane_dict,
    )
    if return_planes:
        return decision_plane_dict

def test_get_segment_lines():
    from brachyutils.geometry.catheter_utils.catheter_cluster_box_utils import (
        get_segment_lines, grid_on_plane, segment_lines_to_ply)
    insertion_point_spacing_mm = 10.
    decision_planes = test_obb_planes(return_planes=True)
    outdir = "data_test/test_export_plan/prostate/line_connectors_from_contours"
    inferior_plane_grid = grid_on_plane(
        plane_origin = decision_planes[0]["origin"],
        obb_T = decision_planes[0]["transform"],
        extents = decision_planes[0]["extents"],
        insertion_point_spacing_mm = insertion_point_spacing_mm,
    )
    print("inf normal:      ", decision_planes[0]["normal"])
    print("sup normal:      ", decision_planes[1]["normal"])
    print("inf transform Z: ",  decision_planes[0]["transform"][:3, 2])
    print("sup extents:     ", decision_planes[1]["extents"])
    point_pairs = get_segment_lines(
        departure_plane = decision_planes[0],
        departure_plane_grid = inferior_plane_grid,
        landing_plane = decision_planes[1],
        Config_Catheter_Rotation = Config_Catheter_Rotation()
        )
    segment_lines_to_ply(
        out_ply_dir=outdir,
        point_pairs=point_pairs,
        )

def test_generate_candidate_segments():
    from brachyutils.geometry.catheter_utils.catheter_cluster_box_utils import generate_candidate_segments
    outdir = "data_test/test_export_plan/prostate/line_connectors_from_contours"
    mesh_dict = get_test_structure_meshes()
    valid_lines, plane_dict = generate_candidate_segments(
        mesh_dict=mesh_dict,
        insertion_point_spacing_mm=15,
        oar_danger_dist_mm=5,
        target_structures=["CTV"],
        Config_Catheter_Rotation=Config_Catheter_Rotation(),
        bb_margin_mm = 5,
        bb_box_rotation_deg = 12,
        bb_num_planes = 3,
    )
    decision_planes_to_ply(
        out_ply_dir=outdir,
        decision_plane_dict=plane_dict
    )
    segment_lines_to_ply(
        out_ply_dir=outdir,
        point_pairs=valid_lines,
        )

def test_gen_catheter_table_from_contours():
    from brachyutils.geometry.catheter_utils.catheter_cluster_box_utils import gen_catheter_table_from_contours
    from brachyutils.geometry.phantom_utils import BrachyPhantom
    from brachyutils.geometry.catheter_utils.config_cathgen import Config_Catheter_Rotation

    dir_dicom = Path("data_test/prostate-glen-p1-dcm")
    outdir = "data_test/test_export_plan/prostate/line_connectors_from_contours"
    pth_struct = list(dir_dicom.glob("RS*.dcm"))[0]
    phant:BrachyPhantom = BrachyPhantom(
        dir_dicom=dir_dicom,
        pth_structures_file=pth_struct)
    mesh_dict = phant.get_structure_mask(
        query_structure_list=["CTV", "urethra", "rectum"],
        mask_type=Trimesh, strict_name_match=False)
    cat_table = gen_catheter_table_from_contours(
        mesh_dict=mesh_dict,
        target_structures=["CTV"],
        grid_n=5,
        out_ply_dir=outdir,
        perpendicular=False,
        Config_Catheter_Rotation=Config_Catheter_Rotation()
    )

    # let's export the catheter table to json and to .ply for visualization
    cat_table[0].write_to_ply(
        dir_ply=Path(outdir)
    )
    print("break point here")

def test_cluster_box(
    return_box:bool=False,
    export_to_ply:bool=False,
    use_cvt:bool=False
    ):
    outdir = "data_test/test_export_plan/prostate/clusterbox"
    structure_dict = get_test_structure_meshes()
    insertion_point_spacing_mm = 5
    oar_collision_margin_mm = 4
    target_structure_names = ["CTV"]
    config_catheter_rotation = Config_Catheter_Rotation(
        x_anlge_max=8,
        x_anlge_step=4,
        y_anlge_max=8,
        y_anlge_step=4,
    )
    num_decision_planes=3
    box_rotation_deg=0
    box_margin = 5
    num_physical_catheters = 22
    if use_cvt:
        generation_mode = "cvt"
        outdir = "data_test/test_export_plan/prostate/clusterbox_cvt"
    t0 = time()
    cc_box = ClusterBox(
        structure_dict = structure_dict,
        insertion_point_spacing_mm = insertion_point_spacing_mm,
        oar_collision_margin_mm = oar_collision_margin_mm,
        target_structure_names = target_structure_names,
        config_catheter_rotation = config_catheter_rotation,
        num_decision_planes=num_decision_planes,
        box_rotation_deg=box_rotation_deg,
        box_margin_mm=box_margin,
        num_physical_catheters=num_physical_catheters,
        generation_mode=generation_mode,
    )
    t1 = time()
    if export_to_ply:
        cc_box.to_ply(out_ply_dir=outdir)
    print(f"ClusterBox generation time: {t1-t0:.2f} seconds")

    if return_box:
        return cc_box

def test_add_catheters():
    cc_box = test_cluster_box(return_box=True, use_cvt=True)
    cc_box.insertion_point_spacing_mm = 3     # free up room next to the initial catheters
    num_before = len(cc_box)
    assert len(cc_box.catheter_table.catheters_dict) == num_before

    assert cc_box.add_catheters(2) == "added"
    assert cc_box.num_physical_catheters == num_before + 2
    assert len(cc_box.catheter_table.catheters_dict) == num_before + 2

    # a request beyond the capacity leaves the box unchanged
    too_many = cc_box.max_num_catheters - len(cc_box) + 1
    assert cc_box.add_catheters(too_many) == "capacity is reached"
    assert len(cc_box) == cc_box.num_physical_catheters == num_before + 2
def test_catheter_table_from_clusterbox():
    cc_box = test_cluster_box(True)
    cath_table = cc_box.catheter_table
    print(cath_table.info())

def test_all_segment_dict():
    cc_box = test_cluster_box(True)
    seg_dict = cc_box.all_segments_dict
    print(seg_dict[(1,30,2)])

def test_cluster_getitem():
    cluster_box = test_cluster_box(return_box=True)
    cluster = cluster_box.cluster_dict["(0,2)"]
    
    print("test get segment by index")
    print(cluster[2])
    print("test get segment by name_id")
    print(cluster["(0,2)_3"])
    print("test get segment by slice")
    print(cluster[1:])

def test_cluster_box_getitem():
    cluster_box = test_cluster_box(return_box=True)
    print(cluster_box["(1,43)_3"])
    print(cluster_box["(1,43)_2"])
    # print(cluster_box[1])
    found_segs =  cluster_box[1][1:3][0:1]
    print(f"length of foun segs: {len(found_segs)}")
    print(f"type of found segs: {type(found_segs)}")
    print(cluster_box[0][:][:])

def test_get_parent_segments():
    c_box = test_cluster_box(return_box=True)
    child_cluster_name = "(1,23)"
    parents = c_box.get_parent_segments(child_cluster_name)
    print(len(parents))
    print(parents)

def test_get_colliding_segments():
    outdir = Path("data_test/test_export_plan/prostate/colliding_lines")

    c_box = test_cluster_box(return_box=True)
    colliding_segments = c_box.get_colliding_segments()
    for seg_pair in colliding_segments:
        pair_name = f"{seg_pair[0].name_id}_{seg_pair[1].name_id}"
        segment_lines_to_ply(
            out_ply_dir=outdir/pair_name,
            point_pairs=[seg.line for seg in seg_pair]
        )
        # break

if __name__ == "__main__":
    # test_obb_planes()
    # test_get_segment_lines()
    # test_generate_candidate_segments()
    # test_gen_catheter_table_from_contours()
    test_cluster_box(
        return_box=False,
        export_to_ply=True,
        use_cvt=True
    )
    # test_catheter_table_from_clusterbox()
    # test_all_segment_dict()
    # test_cluster_getitem()
    # test_cluster_box_getitem()
    # test_get_parent_segments()
    # test_get_colliding_segments()