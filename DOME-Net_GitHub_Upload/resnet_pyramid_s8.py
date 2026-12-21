"""
Dual-branch ResNet open-set model with spatial pyramid fusion —— 版本 s8

与 s1 的唯一区别：把两个金字塔的对齐尺寸【交换回正确的一侧】。
    s1（原实现，对齐尺寸与分支错配）：
        支路 A = 单步输入（heatmaps 5x227x99）-> 特征图 256x15x7  -> 拉到 28x28（宽 4 倍复制）
        支路 B = 五步输入（heatmaps5 5x227x495）-> 特征图 256x15x31 -> 压到 14x14（时间列压缩一半）
    s8（本文件）：
        支路 A = 单步输入 -> 256x15x7  -> 对齐 14x14
        支路 B = 五步输入 -> 256x15x31 -> 对齐 28x28
    即：五步(长)支路享受大分辨率、单步(短)支路用较小分辨率，与两条支路的时间跨度一致。

其余全部不变：主干、U-Net 编解码器、跳连、损失、推理方式；
参数量与 state_dict 键名与 s1 完全相同（只改了 2 个非参数的配置值）。

实际逐层尺寸（实测）：
    单步支路：conv1 64x114x50 -> maxpool 64x57x25 -> layer1 64x57x25
             -> layer2 128x29x13 -> layer3 256x15x7
    五步支路：conv2 64x114x248 -> maxpool2 64x57x124 -> layer5 64x57x124
             -> layer6 128x29x62 -> layer7 256x15x31

训练/推理接口与 s1 完全一致：
    loss, logits, emb, ce_loss, metric_loss, aux = model(x, z, labels, compute_metric_loss=True)
    logits, emb = model(x, z, return_features=True)
    distances, pred, score = model.prototype_predict(emb)

Training:
    loss, logits, emb, ce_loss, metric_loss, aux = model(
        x, z, labels, compute_metric_loss=True
    )

Evaluation:
    logits, emb = model(x, z, return_features=True)
    distances, pred, score = model.prototype_predict(emb)

score is nearest prototype distance. Larger means more likely unknown.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.shortcut(x)
        return F.relu(out)


@dataclass(frozen=True)
class MetricLossWeights:
    pull: float = 1.0
    push: float = 0.5
    supcon: float = 0.2


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        act: str = "leaky_relu",
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm2d(out_ch)
        if act == "relu":
            self.act = nn.ReLU(inplace=True)
        else:
            self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class SpatialPyramidFusion(nn.Module):
    """
    独立空间金字塔模块
    流程：1x1降维 -> Encoder(3层) -> Decoder(2层跳连) -> AdaptivePool统一尺寸 -> 1x1降维融合 -> 1D向量
    """

    def __init__(
            self,
            in_channels: int = 256,
            base_channels: int = 64,
            embedding_dim: int = 64,
            align_size: Tuple[int, int] = (14, 14),  # 新增：允许外部指定池化对齐尺寸
            dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.align_size = align_size
        self.eps = 1.0e-6

        # 1. 进来先 1x1 卷积降通道 (如 256 -> 64)
        self.stem = ConvBNAct(in_channels, base_channels, kernel_size=1, stride=1, padding=0)

        # 2. 编码器 (一边升通道一边降尺寸)
        self.enc1 = ConvBNAct(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1)
        self.enc2 = ConvBNAct(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1)

        # 3. 解码器 (反向重构并利用跳跃连接)
        self.dec1 = ConvBNAct(base_channels * 4 + base_channels * 2, base_channels * 2, kernel_size=3, stride=1,
                              padding=1)
        self.dec2 = ConvBNAct(base_channels * 2 + base_channels, base_channels, kernel_size=3, stride=1, padding=1)

        # 4. 多尺度特征融合的 1x1 卷积降维 (通道数: 64(s0) + 128(s1) + 256(s2) = 448 -> 128)
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(base_channels * 7, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.embedding = nn.Sequential(
            nn.Linear(128, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # s0: [B, 64, H, W]
        s0 = self.stem(x)
        # s1: [B, 128, H/2, W/2]
        s1 = self.enc1(s0)
        # s2: [B, 256, H/4, W/4]
        s2 = self.enc2(s1)

        # 解码器（重构空间细节）
        u1 = F.interpolate(s2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.dec1(torch.cat([u1, s1], dim=1))

        u0 = F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        u0 = self.dec2(torch.cat([u0, s0], dim=1))

        # ==========================================
        # 核心：使用自适应池化，将三层对齐到指定的 align_size
        # ==========================================
        u0_aligned = F.adaptive_avg_pool2d(u0, self.align_size)
        u1_aligned = F.adaptive_avg_pool2d(u1, self.align_size)
        s2_aligned = F.adaptive_avg_pool2d(s2, self.align_size)  # 顶层无需重构，直接用

        # 按通道拼接 [B, 64+128+256, align_H, align_W] = [B, 448, align_H, align_W]
        multi_scale_fused = torch.cat([u0_aligned, u1_aligned, s2_aligned], dim=1)
        # 1x1 降维
        fmap = self.fuse_conv(multi_scale_fused)  # [B, 128, align_H, align_W]


        pooled = fmap.mean(dim=(2, 3))
        emb = self.embedding(pooled)
        emb = F.normalize(emb, p=2, dim=1, eps=self.eps)
        return fmap, emb

class PrototypeMetricLoss(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        embedding_dim: int = 64,
        momentum: float = 0.95,
        margin: float = 0.9,
        temperature: float = 0.1,
        eps: float = 1.0e-6,
        loss_weights: MetricLossWeights = MetricLossWeights(),
        ema_scheme: str = "batch",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.momentum = momentum
        if ema_scheme not in {"batch", "sample", "micro4"}:
            raise ValueError("ema_scheme must be 'batch', 'sample', or 'micro4'")
        self.ema_scheme = ema_scheme
        self.margin = margin
        self.temperature = temperature
        self.eps = eps
        self.loss_weights = loss_weights

        self.register_buffer("centers", torch.zeros(num_classes, embedding_dim))
        self.register_buffer("counts", torch.zeros(num_classes))

    def _norm(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        return F.normalize(x, p=2, dim=dim, eps=self.eps)

    def _get_batch_prototypes(
        self, emb: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        centers_old = self._norm(self.centers.detach().clone(), dim=1)
        present_mask = torch.zeros(self.num_classes, dtype=torch.bool, device=emb.device)
        prototypes = []

        for class_idx in range(self.num_classes):
            class_mask = labels == class_idx
            if class_mask.any():
                proto = emb[class_mask].mean(dim=0)
                proto = self._norm(proto, dim=0)
                present_mask[class_idx] = True
            else:
                proto = centers_old[class_idx]
            prototypes.append(proto)

        return torch.stack(prototypes, dim=0), present_mask

    def _prototype_pull_push_loss(
        self, emb: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        prototypes, present_mask = self._get_batch_prototypes(emb, labels)
        valid_mask = self.counts > 0
        valid_for_negative = valid_mask | present_mask

        target_proto = prototypes[labels]
        pos_cos = (emb * target_proto).sum(dim=1).clamp(-1.0, 1.0)
        pull_loss = (1.0 - pos_cos).mean()
        pos_dist = torch.norm(emb - target_proto, p=2, dim=1).mean()

        active = torch.where(present_mask)[0]
        nearest_negative_distances = []
        for class_idx in active:
            neg_mask = valid_for_negative.clone()
            neg_mask[class_idx] = False
            if neg_mask.any():
                d = torch.cdist(
                    prototypes[class_idx].view(1, -1), prototypes[neg_mask], p=2
                ).view(-1)
                nearest_negative_distances.append(d.min())

        if nearest_negative_distances:
            neg_dists = torch.stack(nearest_negative_distances)
            push_loss = F.relu(self.margin - neg_dists).pow(2).mean()
            neg_dist = neg_dists.mean()
        else:
            push_loss = emb.new_zeros(())
            neg_dist = emb.new_zeros(())

        loss = self.loss_weights.pull * pull_loss + self.loss_weights.push * push_loss
        aux = {
            "proto_pull": pull_loss.detach(),
            "proto_push": push_loss.detach(),
            "proto_pos_dist": pos_dist.detach(),
            "proto_neg_dist": neg_dist.detach(),
            "proto_margin": (neg_dist - pos_dist).detach(),
        }
        return loss, aux

    def _supervised_contrastive_loss(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        batch_size = emb.size(0)
        if batch_size <= 1:
            return emb.new_zeros(())

        logits = torch.matmul(emb, emb.t()) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()

        self_mask = torch.eye(batch_size, dtype=torch.bool, device=emb.device)
        pos_mask = labels.view(-1, 1).eq(labels.view(1, -1)) & (~self_mask)

        exp_logits = torch.exp(logits) * (~self_mask).float()
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(self.eps))

        pos_count = pos_mask.sum(dim=1)
        valid = pos_count > 0
        if not valid.any():
            return emb.new_zeros(())

        mean_log_prob_pos = (log_prob * pos_mask.float()).sum(dim=1)[valid] / pos_count[valid]
        return -mean_log_prob_pos.mean()

    def compute_loss(
        self, emb: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        emb = self._norm(emb, dim=1)
        proto_loss, aux = self._prototype_pull_push_loss(emb, labels)
        supcon_loss = self._supervised_contrastive_loss(emb, labels)
        total = proto_loss + self.loss_weights.supcon * supcon_loss

        aux["supcon"] = supcon_loss.detach()
        aux["metric_total"] = total.detach()
        self._update_centers(emb, labels)
        return total, aux

    @torch.no_grad()
    def _update_centers(self, emb: torch.Tensor, labels: torch.Tensor) -> None:
        if getattr(self, "ema_scheme", "batch") == "micro4":
            for start in range(0, emb.size(0), 4):
                self._update_centers_batch(
                    emb[start:start + 4], labels[start:start + 4]
                )
            return
        self._update_centers_batch(emb, labels)

    @torch.no_grad()
    def _update_centers_batch(
        self, emb: torch.Tensor, labels: torch.Tensor
    ) -> None:
        batch_counts = torch.bincount(labels, minlength=self.num_classes).float()
        for class_idx in torch.where(batch_counts > 0)[0]:
            class_int = int(class_idx.item())
            class_emb = emb[labels == class_int]
            batch_proto = class_emb.mean(dim=0)
            batch_proto = self._norm(batch_proto, dim=0)

            if self.counts[class_int] == 0:
                self.centers[class_int].copy_(batch_proto)
            else:
                if getattr(self, "ema_scheme", "batch") == "sample":
                    effective_momentum = self.momentum ** batch_counts[class_int].item()
                else:
                    effective_momentum = self.momentum
                self.centers[class_int].mul_(effective_momentum).add_(
                    batch_proto, alpha=1.0 - effective_momentum
                )
                self.centers[class_int].copy_(self._norm(self.centers[class_int], dim=0))
            self.counts[class_int] += batch_counts[class_int]

    @torch.no_grad()
    def distances_to_centers(self, emb: torch.Tensor) -> torch.Tensor:
        emb = self._norm(emb, dim=1)
        centers = self._norm(self.centers, dim=1)
        return torch.cdist(emb, centers, p=2)


class ResNet(nn.Module):
    def __init__(
            self,
            block: type[nn.Module],
            num_blocks: list[int],
            num_classes: int = 10,
            **kwargs,
    ) -> None:
        super().__init__()
        self.in_planes = 64
        self.in_planes1 = 64
        self.num_classes = num_classes
        self.eps = 1.0e-6

        # ============ Branch A (五步) 主干 ============
        self.conv1 = nn.Conv2d(5, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)

        # ============ Branch B (单步) 主干 ============
        self.conv2 = nn.Conv2d(5, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU(inplace=True)
        self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer5 = self._make_layer1(block, 64, num_blocks[0], stride=1)
        self.layer6 = self._make_layer1(block, 128, num_blocks[1], stride=2)
        self.layer7 = self._make_layer1(block, 256, num_blocks[2], stride=2)

        # ============ 独立空间金字塔 ============
        base_channels = kwargs.get("base_channels", 64)
        embedding_dim = kwargs.get("embedding_dim", 64)
        emb_dropout = kwargs.get("embedding_dropout", 0.2)

        # 支路 A（conv1/layer1-3，实际接收【单步】输入 heatmaps 5x227x99）
        #   输入特征图 256x15x7 -> 对齐到 14x14（高 15->14 基本不变，宽 7->14 放大 2 倍）
        self.spatial_pyramid_a = SpatialPyramidFusion(
            in_channels=256, base_channels=base_channels, embedding_dim=embedding_dim,
            align_size=(14, 14), dropout=emb_dropout
        )
        # 支路 B（conv2/layer5-7，实际接收【五步】输入 heatmaps5 5x227x495）
        #   输入特征图 256x15x31 -> 对齐到 28x28（高 15->28 放大，宽 31->28 轻微缩小）
        self.spatial_pyramid_b = SpatialPyramidFusion(
            in_channels=256, base_channels=base_channels, embedding_dim=embedding_dim,
            align_size=(28, 28), dropout=emb_dropout
        )

        # ============ 1D 向量拼接融合层 ============
        self.emb_fusion = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=emb_dropout),
            nn.Linear(embedding_dim, embedding_dim)
        )

        # ============ 分类器与度量学习损失 ============
        dropout = kwargs.get("dropout", 0.5)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 60),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(60, num_classes),
        )

        # 使用占位符，实际请保留你的原有代码
        self.metric_loss = PrototypeMetricLoss(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            momentum=kwargs.get("prototype_momentum", 0.95),
            margin=kwargs.get("prototype_margin", 0.9),
            temperature=kwargs.get("supcon_temperature", 0.1),
            ema_scheme=kwargs.get("prototype_ema_scheme", "batch"),
            loss_weights=MetricLossWeights(
                pull=kwargs.get("prototype_pull_weight", 1.0),
                push=kwargs.get("prototype_push_weight", 0.5),
                supcon=kwargs.get("supcon_weight", 0.2),
            ),
        )
        self.ce_weight = kwargs.get("ce_weight", 0.2)
        self.metric_weight = kwargs.get("metric_weight", 1.0)

    def _make_layer(self, block: type[nn.Module], planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for layer_stride in strides:
            layers.append(block(self.in_planes, planes, layer_stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _make_layer1(self, block: type[nn.Module], planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for layer_stride in strides:
            layers.append(block(self.in_planes1, planes, layer_stride))
            self.in_planes1 = planes * block.expansion
        return nn.Sequential(*layers)

    def extract_features(self, x: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Branch A 直入金字塔 A
        a = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        a3 = self.layer3(self.layer2(self.layer1(a)))
        pyr_map_a, emb_a = self.spatial_pyramid_a(a3)

        # Branch B 直入金字塔 B
        b = self.maxpool2(self.relu2(self.bn2(self.conv2(z))))
        b7 = self.layer7(self.layer6(self.layer5(b)))
        pyr_map_b, emb_b = self.spatial_pyramid_b(b7)

        # 1D 向量拼接融合
        emb_concat = torch.cat([emb_a, emb_b], dim=1)  # [B, embedding_dim * 2]
        final_emb = self.emb_fusion(emb_concat)  # 映射回 [B, embedding_dim]
        final_emb = F.normalize(final_emb, p=2, dim=1, eps=self.eps)

        return pyr_map_a, pyr_map_b, final_emb

    def extract_branch_embeddings(
        self, x: torch.Tensor, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return normalized single-step, five-step, and fused embeddings."""
        a = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        a3 = self.layer3(self.layer2(self.layer1(a)))
        _, emb_a = self.spatial_pyramid_a(a3)

        b = self.maxpool2(self.relu2(self.bn2(self.conv2(z))))
        b7 = self.layer7(self.layer6(self.layer5(b)))
        _, emb_b = self.spatial_pyramid_b(b7)

        final_emb = self.emb_fusion(torch.cat([emb_a, emb_b], dim=1))
        final_emb = F.normalize(final_emb, p=2, dim=1, eps=self.eps)
        return emb_a, emb_b, final_emb

    def forward(
            self,
            x: torch.Tensor,
            z: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
            compute_metric_loss: bool = False,
            return_features: bool = False,
            return_maps: bool = False,
    ):
        # 【核心修复】：接收3个返回值
        pyr_map_a, pyr_map_b, emb = self.extract_features(x, z)

        logits = self.classifier(emb)

        if self.training and compute_metric_loss and labels is not None:
            ce_loss = F.cross_entropy(logits, labels)
            metric_loss, aux = self.metric_loss.compute_loss(emb, labels)
            total_loss = self.ce_weight * ce_loss + self.metric_weight * metric_loss

            aux = {
                **aux,
                "ce_loss": ce_loss.detach(),
                "ce_weight": torch.tensor(self.ce_weight, device=emb.device),
                "metric_weight": torch.tensor(self.metric_weight, device=emb.device),
                "emb_norm": emb.norm(dim=1).mean().detach(),
                # 【修改处】：分别记录 A 和 B 的特征图平均值
                "pyr_map_a_abs_mean": pyr_map_a.abs().mean().detach(),
                "pyr_map_b_abs_mean": pyr_map_b.abs().mean().detach(),
            }
            return total_loss, logits, emb, ce_loss, metric_loss, aux

        if return_maps:
            # 【修改处】：如果是返回特征图，用元组把两个金字塔的图一起返回
            return logits, emb, (pyr_map_a, pyr_map_b)
        if return_features:
            return logits, emb
        return logits

    @torch.no_grad()
    def prototype_predict(self, emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distances = self.metric_loss.distances_to_centers(emb)
        score, pred = distances.min(dim=1)
        return distances, pred, score


def ResNet18(
    num_classes: int = 10,
    embedding_dim: int = 64,
    base_channels: int = 64,
    ce_weight: float = 0.2,
    metric_weight: float = 1.0,
    prototype_momentum: float = 0.95,
    prototype_margin: float = 0.9,
    prototype_ema_scheme: str = "batch",
    prototype_pull_weight: float = 1.0,
    prototype_push_weight: float = 0.5,
    supcon_weight: float = 0.2,
    supcon_temperature: float = 0.1,
    dropout: float = 0.5,
    embedding_dropout: float = 0.2,
) -> ResNet:
    return ResNet(
        BasicBlock,
        [2, 2, 2, 2],
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        base_channels=base_channels,
        ce_weight=ce_weight,
        metric_weight=metric_weight,
        prototype_momentum=prototype_momentum,
        prototype_margin=prototype_margin,
        prototype_ema_scheme=prototype_ema_scheme,
        prototype_pull_weight=prototype_pull_weight,
        prototype_push_weight=prototype_push_weight,
        supcon_weight=supcon_weight,
        supcon_temperature=supcon_temperature,
        dropout=dropout,
        embedding_dropout=embedding_dropout,
    )
