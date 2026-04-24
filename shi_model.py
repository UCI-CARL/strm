"""
Adapted Shi et al. LM_S2GP model for STRM datasets.

Changes from HighlyAccurate/models_kitti.py:
- Camera intrinsics are configurable per dataset (not hardcoded for KITTI)
- Ground images are square (256x256) instead of 256x1024
- Satellite coverage is dataset-dependent
- Imports from HighlyAccurate/ for VGG, jacobian, RNNs
"""

import torch
import torch.nn as nn
import numpy as np

import shi_utils as utils
from shi_lib.VGG import VGGUnet
from shi_lib.jacobian import grid_sample

EPS = utils.EPS


def loss_func(loss_method, ref_feat_list, pred_feat_dict, gt_feat_dict,
              shift_lats, shift_lons, thetas,
              gt_shift_lat, gt_shift_lon, gt_theta,
              pred_uv_dict, gt_uv_dict,
              coe_shift_lat=100, coe_shift_lon=100, coe_theta=100,
              coe_L1=100, coe_L2=100, coe_L3=100, coe_L4=100):
    B = gt_shift_lat.shape[0]

    shift_lat_delta0 = torch.abs(shift_lats - gt_shift_lat[:, None, None])
    shift_lon_delta0 = torch.abs(shift_lons - gt_shift_lon[:, None, None])
    thetas_delta0 = torch.abs(thetas - gt_theta[:, None, None])

    shift_lat_delta = torch.mean(shift_lat_delta0, dim=0)
    shift_lon_delta = torch.mean(shift_lon_delta0, dim=0)
    thetas_delta = torch.mean(thetas_delta0, dim=0)

    shift_lat_decrease = shift_lat_delta[0] - shift_lat_delta[-1]
    shift_lon_decrease = shift_lon_delta[0] - shift_lon_delta[-1]
    thetas_decrease = thetas_delta[0] - thetas_delta[-1]

    losses = (coe_shift_lat * shift_lat_delta +
              coe_shift_lon * shift_lon_delta +
              coe_theta * thetas_delta)
    loss_decrease = losses[0] - losses[-1]
    loss = torch.mean(losses)
    loss_last = losses[-1]

    return (loss, loss_decrease, shift_lat_decrease, shift_lon_decrease,
            thetas_decrease, loss_last,
            shift_lat_delta[-1], shift_lon_delta[-1], thetas_delta[-1],
            None, None, None, None)


class LM_S2GP(nn.Module):
    """Satellite-to-Ground-Projection LM optimizer, adapted for STRM data."""

    def __init__(self, args):
        super(LM_S2GP, self).__init__()
        self.args = args
        self.level = args.level
        self.N_iters = args.N_iters
        self.using_weight = args.using_weight
        self.loss_method = args.loss_method

        self.SatFeatureNet = VGGUnet(self.level)
        self.GrdFeatureNet = VGGUnet(self.level)

        if args.rotation_range > 0:
            self.damping = nn.Parameter(
                torch.zeros(size=(1, 3), dtype=torch.float32, requires_grad=True))
        else:
            self.damping = nn.Parameter(
                torch.zeros(size=(), dtype=torch.float32, requires_grad=True))

        ori_grdH = args.grd_h
        ori_grdW = args.grd_w

        ori_camera_k = torch.tensor(args.camera_k, dtype=torch.float32).unsqueeze(0)

        xyz_grds = []
        for level in range(4):
            grd_H = ori_grdH / (2 ** (3 - level))
            grd_W = ori_grdW / (2 ** (3 - level))
            xyz_grd, mask, xyz_w = self._grd_img2cam(
                grd_H, grd_W, ori_grdH, ori_grdW, ori_camera_k)
            xyz_grds.append((xyz_grd, mask, xyz_w))
        self.xyz_grds = xyz_grds

        self.meters_per_pixel = []
        meter_per_pixel = utils.get_meter_per_pixel()
        for level in range(4):
            self.meters_per_pixel.append(meter_per_pixel * (2 ** (3 - level)))

    def _grd_img2cam(self, grd_H, grd_W, ori_grdH, ori_grdW, ori_camera_k):
        camera_height = utils.get_camera_height()
        camera_k = ori_camera_k.clone()
        camera_k[:, :1, :] = ori_camera_k[:, :1, :] * grd_W / ori_grdW
        camera_k[:, 1:2, :] = ori_camera_k[:, 1:2, :] * grd_H / ori_grdH
        camera_k_inv = torch.inverse(camera_k)

        v, u = torch.meshgrid(
            torch.arange(0, grd_H, dtype=torch.float32),
            torch.arange(0, grd_W, dtype=torch.float32),
            indexing='ij')
        uv1 = torch.stack([u, v, torch.ones_like(u)], dim=-1).unsqueeze(dim=0)
        xyz_w = torch.sum(camera_k_inv[:, None, None, :, :] * uv1[:, :, :, None, :], dim=-1)

        w = camera_height / torch.where(
            torch.abs(xyz_w[..., 1:2]) > EPS, xyz_w[..., 1:2],
            EPS * torch.ones_like(xyz_w[..., 1:2]))
        xyz_grd = xyz_w * w
        mask = (xyz_grd[..., -1] > 0).float()

        return xyz_grd, mask, xyz_w

    def grd2cam2world2sat(self, ori_shift_u, ori_shift_v, ori_heading, level,
                          satmap_sidelength, require_jac=False):
        B, _ = ori_heading.shape
        heading = ori_heading * self.args.rotation_range / 180 * np.pi
        shift_u = ori_shift_u * self.args.shift_range_lon
        shift_v = ori_shift_v * self.args.shift_range_lat

        cos = torch.cos(heading)
        sin = torch.sin(heading)
        zeros = torch.zeros_like(cos)
        ones = torch.ones_like(cos)
        R = torch.cat([cos, zeros, -sin, zeros, ones, zeros, sin, zeros, cos], dim=-1)
        R = R.view(B, 3, 3)

        camera_height = utils.get_camera_height()
        height = camera_height * torch.ones_like(shift_u[:, :1])
        T0 = torch.cat([shift_v, height, -shift_u], dim=-1)
        T = torch.sum(-R * T0[:, None, :], dim=-1)

        xyz_grd = self.xyz_grds[level][0].detach().to(ori_shift_u.device).repeat(B, 1, 1, 1)
        mask = self.xyz_grds[level][1].detach().to(ori_shift_u.device).repeat(B, 1, 1)
        grd_H, grd_W = xyz_grd.shape[1:3]

        xyz = torch.sum(R[:, None, None, :, :] * xyz_grd[:, :, :, None, :], dim=-1) + T[:, None, None, :]

        R_sat = torch.tensor([0, 0, 1, 1, 0, 0], dtype=torch.float32,
                             device=ori_shift_u.device, requires_grad=True).reshape(2, 3)
        zx = torch.sum(R_sat[None, None, None, :, :] * xyz[:, :, :, None, :], dim=-1)

        meter_per_pixel = utils.get_meter_per_pixel()
        meter_per_pixel *= utils.get_process_satmap_sidelength() / satmap_sidelength
        sat_uv = zx / meter_per_pixel + satmap_sidelength / 2

        if require_jac:
            dR_dtheta = self.args.rotation_range / 180 * np.pi * \
                        torch.cat([-sin, zeros, -cos, zeros, zeros, zeros,
                                   cos, zeros, -sin], dim=-1)
            dR_dtheta = dR_dtheta.view(B, 3, 3)

            dT0_dshiftu = self.args.shift_range_lon * torch.tensor(
                [0., 0., -1.], dtype=torch.float32,
                device=ori_shift_u.device, requires_grad=True).view(1, 3).repeat(B, 1)
            dT0_dshiftv = self.args.shift_range_lat * torch.tensor(
                [1., 0., 0.], dtype=torch.float32,
                device=ori_shift_u.device, requires_grad=True).view(1, 3).repeat(B, 1)

            dxyz_dshiftu = torch.sum(-R * dT0_dshiftu[:, None, :], dim=-1)[:, None, None, :] \
                .repeat([1, grd_H, grd_W, 1])
            dxyz_dshiftv = torch.sum(-R * dT0_dshiftv[:, None, :], dim=-1)[:, None, None, :] \
                .repeat([1, grd_H, grd_W, 1])
            dxyz_dtheta = (torch.sum(dR_dtheta[:, None, None, :, :] *
                                     xyz_grd[:, :, :, None, :], dim=-1) +
                           torch.sum(-dR_dtheta * T0[:, None, :], dim=-1)[:, None, None, :])

            duv_dshiftu = (1 / meter_per_pixel *
                           torch.sum(R_sat[None, None, None, :, :] *
                                     dxyz_dshiftu[:, :, :, None, :], dim=-1))
            duv_dshiftv = (1 / meter_per_pixel *
                           torch.sum(R_sat[None, None, None, :, :] *
                                     dxyz_dshiftv[:, :, :, None, :], dim=-1))
            duv_dtheta = (1 / meter_per_pixel *
                          torch.sum(R_sat[None, None, None, :, :] *
                                    dxyz_dtheta[:, :, :, None, :], dim=-1))

            return sat_uv, mask, duv_dshiftu, duv_dshiftv, duv_dtheta

        return sat_uv, mask, None, None, None

    def project_map_to_grd(self, sat_f, sat_c, shift_u, shift_v, heading,
                           level, require_jac=True):
        B, C, satmap_sidelength, _ = sat_f.size()

        uv, mask, jac_shiftu, jac_shiftv, jac_heading = self.grd2cam2world2sat(
            shift_u, shift_v, heading, level, satmap_sidelength, require_jac)

        if require_jac:
            jac = torch.stack([jac_shiftu, jac_shiftv, jac_heading], dim=0)
        else:
            jac = None

        sat_f_trans, new_jac = grid_sample(sat_f, uv, jac)
        sat_f_trans = sat_f_trans * mask[:, None, :, :]
        if require_jac:
            new_jac = new_jac * mask[None, :, None, :, :]

        if sat_c is not None:
            sat_c_trans, _ = grid_sample(sat_c, uv)
            sat_c_trans = sat_c_trans * mask[:, None, :, :]
        else:
            sat_c_trans = None

        return sat_f_trans, sat_c_trans, new_jac, uv * mask[:, :, :, None], mask

    def LM_update(self, shift_u, shift_v, theta, sat_feat_proj, sat_conf_proj,
                  grd_feat, grd_conf, dfeat_dpose):
        if self.args.rotation_range == 0:
            dfeat_dpose = dfeat_dpose[:2, ...]
        elif self.args.shift_range_lat == 0 and self.args.shift_range_lon == 0:
            dfeat_dpose = dfeat_dpose[2:, ...]

        N, B, C, H, W = dfeat_dpose.shape
        if self.args.train_damping:
            min_, max_ = -6, 5
            damping = 10. ** (min_ + self.damping.sigmoid() * (max_ - min_))
        else:
            damping = (self.args.damping * torch.ones(size=(1, N), dtype=torch.float32,
                                                      requires_grad=True)).to(dfeat_dpose.device)

        dfeat_dpose = dfeat_dpose.reshape(N, B, -1)
        sat_feat_proj = sat_feat_proj.reshape(B, -1)
        grd_feat = grd_feat.reshape(B, -1)

        sat_feat_norm = torch.norm(sat_feat_proj, p=2, dim=-1)
        sat_feat_norm = torch.maximum(sat_feat_norm, 1e-6 * torch.ones_like(sat_feat_norm))
        sat_feat_proj = sat_feat_proj / sat_feat_norm[:, None]
        dfeat_dpose = dfeat_dpose / sat_feat_norm[None, :, None]

        grd_feat_norm = torch.norm(grd_feat, p=2, dim=-1)
        grd_feat_norm = torch.maximum(grd_feat_norm, 1e-6 * torch.ones_like(grd_feat_norm))
        grd_feat = grd_feat / grd_feat_norm[:, None]

        r = sat_feat_proj - grd_feat

        weight = torch.ones([B, grd_feat.shape[-1]], dtype=torch.float32,
                            device=shift_u.device, requires_grad=True)

        J = dfeat_dpose.permute(1, 2, 0)
        temp = J.transpose(1, 2) * weight.unsqueeze(dim=1)
        Hessian = temp @ J

        diag_H = torch.eye(Hessian.shape[-1], requires_grad=True).unsqueeze(dim=0).repeat(
            B, 1, 1).to(Hessian.device)

        delta_pose = -torch.inverse(Hessian + damping * diag_H) \
                     @ temp @ r.reshape(B, -1, 1)

        if self.args.rotation_range == 0:
            shift_u_new = shift_u + delta_pose[:, 0:1, 0]
            shift_v_new = shift_v + delta_pose[:, 1:2, 0]
            theta_new = theta
        elif self.args.shift_range_lat == 0 and self.args.shift_range_lon == 0:
            theta_new = theta + delta_pose[:, 0:1, 0]
            shift_u_new = shift_u
            shift_v_new = shift_v
        else:
            shift_u_new = shift_u + delta_pose[:, 0:1, 0]
            shift_v_new = shift_v + delta_pose[:, 1:2, 0]
            theta_new = theta + delta_pose[:, 2:3, 0]

            rand_u = torch.distributions.uniform.Uniform(-1, 1).sample([B, 1]).to(shift_u.device)
            rand_v = torch.distributions.uniform.Uniform(-1, 1).sample([B, 1]).to(shift_u.device)
            rand_u.requires_grad = True
            rand_v.requires_grad = True
            shift_u_new = torch.where((shift_u_new > -2.5) & (shift_u_new < 2.5),
                                      shift_u_new, rand_u)
            shift_v_new = torch.where((shift_v_new > -2.5) & (shift_v_new < 2.5),
                                      shift_v_new, rand_v)

        return shift_u_new, shift_v_new, theta_new

    def forward(self, sat_map, grd_img_left, gt_shiftu=None, gt_shiftv=None,
                gt_heading=None, mode='train', file_name=None, loop=0, level_first=0):
        B, _, ori_grdH, ori_grdW = grd_img_left.shape

        sat_feat_list, sat_conf_list = self.SatFeatureNet(sat_map)
        grd_feat_list, grd_conf_list = self.GrdFeatureNet(grd_img_left)

        shift_u = torch.zeros([B, 1], dtype=torch.float32, requires_grad=True,
                              device=sat_map.device)
        shift_v = torch.zeros([B, 1], dtype=torch.float32, requires_grad=True,
                              device=sat_map.device)
        heading = torch.zeros([B, 1], dtype=torch.float32, requires_grad=True,
                              device=sat_map.device)

        pred_feat_dict = {}
        pred_uv_dict = {}
        gt_uv_dict = {}
        gt_feat_dict = {}
        shift_us_all = []
        shift_vs_all = []
        headings_all = []

        for iter_idx in range(self.N_iters):
            shift_us = []
            shift_vs = []
            headings = []
            for level in range(len(sat_feat_list)):
                sat_feat = sat_feat_list[level]
                sat_conf = sat_conf_list[level]
                grd_feat = grd_feat_list[level]
                grd_conf = grd_conf_list[level]

                grd_H, grd_W = grd_feat.shape[-2:]
                sat_feat_proj, sat_conf_proj, dfeat_dpose, sat_uv, mask = \
                    self.project_map_to_grd(sat_feat, sat_conf, shift_u, shift_v,
                                           heading, level)

                grd_feat = grd_feat * mask[:, None, :, :]
                grd_conf = grd_conf * mask[:, None, :, :]

                sat_feat_new = sat_feat_proj[:, :, grd_H // 2:, :]
                grd_feat_new = grd_feat[:, :, grd_H // 2:, :]
                grd_conf_new = grd_conf[:, :, grd_H // 2:, :]
                sat_conf_new = sat_conf_proj[:, :, grd_H // 2:, :]
                dfeat_dpose_new = dfeat_dpose[:, :, :, grd_H // 2:, :]

                shift_u_new, shift_v_new, heading_new = self.LM_update(
                    shift_u, shift_v, heading,
                    sat_feat_new, sat_conf_new,
                    grd_feat_new, grd_conf_new,
                    dfeat_dpose_new)

                shift_us.append(shift_u_new[:, 0])
                shift_vs.append(shift_v_new[:, 0])
                headings.append(heading_new[:, 0])

                shift_u = shift_u_new.clone()
                shift_v = shift_v_new.clone()
                heading = heading_new.clone()

                if level not in pred_feat_dict.keys():
                    pred_feat_dict[level] = [sat_feat_proj]
                else:
                    pred_feat_dict[level].append(sat_feat_proj)

            shift_us_all.append(torch.stack(shift_us, dim=1))
            shift_vs_all.append(torch.stack(shift_vs, dim=1))
            headings_all.append(torch.stack(headings, dim=1))

        shift_lats = torch.stack(shift_vs_all, dim=1)
        shift_lons = torch.stack(shift_us_all, dim=1)
        thetas = torch.stack(headings_all, dim=1)

        if mode == 'train':
            coe_heading = self.args.coe_heading if self.args.rotation_range > 0 else 0

            loss, loss_decrease, shift_lat_decrease, shift_lon_decrease, \
                thetas_decrease, loss_last, shift_lat_last, shift_lon_last, \
                theta_last, L1_loss, L2_loss, L3_loss, L4_loss = \
                loss_func(self.args.loss_method, grd_feat_list, pred_feat_dict,
                          gt_feat_dict, shift_lats, shift_lons, thetas,
                          gt_shiftv[:, 0], gt_shiftu[:, 0], gt_heading[:, 0],
                          pred_uv_dict, gt_uv_dict,
                          self.args.coe_shift_lat, self.args.coe_shift_lon,
                          coe_heading,
                          self.args.coe_L1, self.args.coe_L2,
                          self.args.coe_L3, self.args.coe_L4)

            return (loss, loss_decrease, shift_lat_decrease, shift_lon_decrease,
                    thetas_decrease, loss_last, shift_lat_last, shift_lon_last,
                    theta_last, L1_loss, L2_loss, L3_loss, L4_loss, grd_conf_list)
        else:
            return shift_lats[:, -1, -1], shift_lons[:, -1, -1], thetas[:, -1, -1]
