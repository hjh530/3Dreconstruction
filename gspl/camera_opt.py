"""CityGS-style camera pose optimization: per-camera learnable delta dx(3)+drot(6D)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def rotation_6d_to_matrix(d6):
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


class CameraOptModule(nn.Module):
    """SFM mode: per-camera 9D delta (3D translation, 6D rotation)."""

    def __init__(self, n_cameras, cam_scale=1.0):
        super().__init__()
        self.embeds = nn.Embedding(n_cameras, 9)
        self.cam_scale = cam_scale
        self.register_buffer("identity", torch.tensor([1., 0., 0., 0., 1., 0.]))
        self.zero_init()

    def zero_init(self):
        nn.init.zeros_(self.embeds.weight)

    def forward(self, camtoworlds, cam_ids):
        deltas = self.embeds(cam_ids)
        dx, drot = deltas[..., :3], deltas[..., 3:]
        rot = rotation_6d_to_matrix(drot + self.identity.expand(camtoworlds.shape[:-2] + (6,)))
        T = torch.eye(4, device=deltas.device).repeat(camtoworlds.shape[:-2] + (1, 1))
        T[..., :3, :3] = rot
        T[..., :3, 3] = dx * self.cam_scale
        return torch.matmul(camtoworlds, T)


class CameraOptModuleMLP(nn.Module):
    """MLP mode: per-camera embedding → shared MLP → 9D delta."""

    def __init__(self, n_cameras, cam_scale=1.0, embed_dim=64, mlp_depth=2):
        super().__init__()
        self.cam_scale = cam_scale
        self.register_buffer("identity", torch.tensor([1., 0., 0., 0., 1., 0.]))

        self.embeds = nn.Embedding(n_cameras, embed_dim)

        layers = []
        for _ in range(mlp_depth):
            layers.append(nn.Linear(embed_dim, embed_dim))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(embed_dim, 9))
        self.mlp = nn.Sequential(*layers)
        self.zero_init()

    def zero_init(self):
        nn.init.zeros_(self.embeds.weight)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, camtoworlds, cam_ids):
        embeddings = self.embeds(cam_ids)
        deltas = self.mlp(embeddings)
        dx, drot = deltas[..., :3], deltas[..., 3:]
        rot = rotation_6d_to_matrix(drot + self.identity.expand(camtoworlds.shape[:-2] + (6,)))
        T = torch.eye(4, device=deltas.device).repeat(camtoworlds.shape[:-2] + (1, 1))
        T[..., :3, :3] = rot
        T[..., :3, 3] = dx * self.cam_scale
        return torch.matmul(camtoworlds, T)
