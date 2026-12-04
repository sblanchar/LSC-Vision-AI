import torch
import torch.nn as nn

class TransformerLSC_V2(nn.Module):

    def __init__(
        self,
        modo,
        d=64,
        t=32,
        clases=50
    ):

        super().__init__()

        assert modo in (
            "geometrico",
            "visual",
            "multimodal"
        )

        self.modo = modo

        def proyeccion(entrada, salida):

            return nn.Sequential(
                nn.Linear(entrada, salida),
                nn.LayerNorm(salida)
            )

        # Proyecciones geometricas por region
        if modo != "visual":

            self.geo_regiones = nn.ModuleList([

                proyeccion(21 * 4, 20),
                proyeccion(21 * 4, 20),
                proyeccion(25 * 4, 16),
                proyeccion(478 * 4, 8)

            ])

        # Rama visual
        if modo != "geometrico":

            self.proy_visual = proyeccion(
                2304, d
            )

        # Fusion multimodal
        if modo == "multimodal":

            self.fusion = proyeccion(
                2 * d, d
            )

        # Codificacion posicional
        self.posicion = nn.Parameter(
            torch.zeros(1, t, d)
        )

        nn.init.normal_(
            self.posicion,
            std=0.02
        )

        self.dropout = nn.Dropout(0.25)

        # Transformer de menor capacidad
        capa = nn.TransformerEncoderLayer(

            d_model=d,
            nhead=4,
            dim_feedforward=128,
            dropout=0.25,
            activation="gelu",
            batch_first=True,
            norm_first=True

        )

        self.encoder = nn.TransformerEncoder(

            capa,
            num_layers=1,
            norm=nn.LayerNorm(d),
            enable_nested_tensor=False

        )

        self.clasificador = nn.Linear(
            d, clases
        )

    def geometria(self, g):

        # Recuperar coordenadas y mascaras
        coords = g[..., :1635].reshape(
            g.shape[0],
            g.shape[1],
            545,
            3
        )

        mascara = g[..., 1635:].unsqueeze(-1)

        puntos = torch.cat(
            [coords, mascara],
            dim=-1
        )

        regiones = [
            (0, 21),
            (21, 42),
            (42, 67),
            (67, 545)
        ]

        representaciones = []

        for capa, (a, b) in zip(
            self.geo_regiones,
            regiones
        ):

            region = puntos[
                :, :, a:b, :
            ].flatten(2)

            representaciones.append(
                capa(region)
            )

        return torch.cat(
            representaciones,
            dim=-1
        )

    def vision(self, v):

        # Centrado temporal parcial
        media = v.mean(
            dim=1,
            keepdim=True
        )

        v = v - 0.75 * media

        return self.proy_visual(v)

    def forward(self, g, v):

        if self.modo == "geometrico":

            x = self.geometria(g)

        elif self.modo == "visual":

            x = self.vision(v)

        else:

            g = self.geometria(g)
            v = self.vision(v)

            x = torch.cat(
                [g, v],
                dim=-1
            )

            x = self.fusion(x)

        x = self.dropout(
            x + self.posicion[:, :x.size(1)]
        )

        x = self.encoder(x)

        x = x.mean(dim=1)

        return self.clasificador(x)