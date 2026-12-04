import torch
import torch.nn as nn

class TransformerLSC(nn.Module):

    def __init__(
        self,
        modo,
        d=128,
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

        # Funcion auxiliar de proyeccion
        def proyeccion(dim_entrada):

            return nn.Sequential(
                nn.Linear(dim_entrada, d),
                nn.LayerNorm(d)
            )

        # Rama geometrica
        if modo != "visual":

            self.proy_geo = proyeccion(2180)

        # Rama visual
        if modo != "geometrico":

            self.proy_visual = proyeccion(2304)

        # Fusion multimodal
        if modo == "multimodal":

            self.fusion = proyeccion(2 * d)

        # Codificacion posicional entrenable
        self.posicion = nn.Parameter(
            torch.zeros(1, t, d)
        )

        nn.init.normal_(
            self.posicion,
            std=0.02
        )

        self.dropout = nn.Dropout(0.1)

        # Bloque Transformer Encoder
        capa = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.encoder = nn.TransformerEncoder(
            capa,
            num_layers=2,
            norm=nn.LayerNorm(d),
            enable_nested_tensor=False
        )

        # Clasificador final
        self.clasificador = nn.Linear(
            d,
            clases
        )

    def forward(self, g, v):

        # Seleccionar modalidad
        if self.modo == "geometrico":

            x = self.proy_geo(g)

        elif self.modo == "visual":

            x = self.proy_visual(v)

        else:

            g = self.proy_geo(g)
            v = self.proy_visual(v)

            x = torch.cat(
                [g, v],
                dim=-1
            )

            x = self.fusion(x)

        # Agregar informacion posicional
        x = self.dropout(
            x + self.posicion[:, :x.size(1)]
        )

        # Procesamiento temporal
        x = self.encoder(x)

        # Agregacion temporal
        x = x.mean(dim=1)

        # Clasificacion
        logits = self.clasificador(x)

        return logits