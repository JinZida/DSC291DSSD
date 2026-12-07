"""Fine-tuning of Presto: a network that was pre-trained on satellite time series learns our yields.

THE NETWORK. One field goes through these layers. The encoder is Presto (nasaharvest/presto,
commit 11e207a6): its code is the upstream single file and its weights are the pre-trained ones.

    input    the c months of the year with a picture (c = 1 ... 12): 10 bands and NDVI per month
    tokens   each month gives 6 tokens, one per band group. Each group has its own Linear layer:
                 RGB        b02 b03 b04     Linear 3 -> 128
                 red edge   b05 b06 b07     Linear 3 -> 128
                 NIR 10 m   b08             Linear 1 -> 128
                 NIR 20 m   b8a             Linear 1 -> 128
                 SWIR       b11 b12         Linear 2 -> 128
                 NDVI       ndvi            Linear 1 -> 128
             + to each token 128 numbers that say what it is:
                 [ month (32, fixed table) | band group (32, learned) | place in the series (64, fixed table) ]
             + 1 position token: Linear 3 -> 128 of latitude 0, longitude 0. All fields get the same
               token, so the network cannot learn where a field is.
             = 1 + 6c tokens of 128 numbers
    block 1  x = x + attention(LayerNorm(x))     8 heads of 16 numbers: each token looks at all tokens
             x = x + mlp(LayerNorm(x))           Linear 128 -> 512, GELU, Linear 512 -> 128
    block 2  the same, with its own weights
    vector   the mean of all tokens, then LayerNorm: 128 numbers per field
    head     Dropout, Linear 128 -> 1: the yield as a z-score, (yield - train mean) / train SD

Dropout (one rate p) is at 4 places in each block and in the head. It is on while the network
learns and off when it predicts.

P0 = the network as it was pre-trained (frozen), with a Ridge head on its vectors (no training step).
PF = the same network after training all its layers on the train fields (fine-tuned). It starts at P0.

ONE TRAINING RUN on the train rows:
    1. z = (yield - train mean) / train SD
    2. the head starts at the Ridge of z on the frozen vectors (so epoch 0 is P0)
    3. each epoch: the train fields in random batches of 64 (256 for Kenya); a batch holds fields with
       the same number of months. Per batch: loss = mean squared error of z; one step of AdamW (or
       Adam); the gradient is clipped to length 1. The head learns 10 times faster than the encoder.
    4. a curve run predicts its validation rows after each epoch. The validation error picks the
       setting and the number of epochs (early stop); the final runs then train that many epochs.
"""
import functools
import hashlib
import importlib.util
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from cropyield import splits
from cropyield.features import BANDS
from cropyield.models import ALPHAS

PRESTO_CODE = os.path.join(os.path.dirname(__file__), "presto_single_file.py")   # the upstream Presto code (one file)
PRESTO_WEIGHTS = "data/models/presto/default_model.pt"                            # the pre-trained weights (not in git)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = (20261029, 20261030, 20261031)     # the first one chooses the setting; all three make the final fits
EPOCHS = 40                                # the most epochs a run trains
HEAD_LR_FACTOR = 10.0                      # the head learns 10 times faster than the encoder
GRAD_CLIP = 1.0
EVAL_BATCH = 1024

# The 12 settings that are tried. "adam" puts the weight decay into the gradient (an L2 penalty);
# "adamw" takes it off the weights at each step (decoupled decay).
BASE = {"optimizer": "adamw", "lr": 1e-4, "weight_decay": 0.01, "dropout": 0.1, "varies": "the base"}
GRID = {
    "g01": BASE,
    "g02": {**BASE, "weight_decay": 0.0, "varies": "no weight decay"},
    "g03": {**BASE, "weight_decay": 1e-4, "varies": "weak weight decay"},
    "g04": {**BASE, "weight_decay": 0.1, "varies": "strong weight decay"},
    "g05": {**BASE, "weight_decay": 1.0, "varies": "very strong weight decay"},
    "g06": {**BASE, "dropout": 0.0, "varies": "no dropout"},
    "g07": {**BASE, "dropout": 0.3, "varies": "more dropout"},
    "g08": {**BASE, "dropout": 0.5, "varies": "much dropout"},
    "g09": {**BASE, "optimizer": "adam", "varies": "L2 in place of decoupled decay"},
    "g10": {**BASE, "optimizer": "adam", "weight_decay": 0.1, "varies": "strong L2"},
    "g11": {**BASE, "lr": 3e-5, "varies": "lower learning rate"},
    "g12": {**BASE, "lr": 3e-4, "varies": "higher learning rate"},
}

# The input has Presto's 17 channels: VV VH | the 10 bands (2 ... 11) | weather | terrain | NDVI (16).
# Radar, weather and terrain are not given: their tokens are never made.
GROUPS = {"S2_RGB": [2, 3, 4], "S2_Red_Edge": [5, 6, 7], "S2_NIR_10m": [8], "S2_NIR_20m": [9],
          "S2_SWIR": [10, 11], "NDVI": [16]}


def batch_size(n_fields):
    """64 fields per batch; 256 for a data set with more than 5,000 fields (Kenya)."""
    return 256 if n_fields > 5000 else 64


# ---------------------------------------------------------------- the network

@functools.cache
def presto_code():
    """The upstream Presto code (one file), loaded as a module."""
    spec = importlib.util.spec_from_file_location("presto_single_file", PRESTO_CODE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.cache
def presto_weights():
    """The pre-trained weights of the whole Presto network (encoder and decoder)."""
    return torch.load(PRESTO_WEIGHTS, map_location="cpu", weights_only=True)


def attention(layer, x):
    """Self-attention with 8 heads: each token takes a weighted mean of all tokens of its field."""
    b, n, width = x.shape
    q, k, v = layer.qkv(x).reshape(b, n, 3, layer.num_heads, layer.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    weights = (q * layer.scale) @ k.transpose(-2, -1)          # (b, 8 heads, n, n)
    weights = layer.attn_drop(weights.softmax(dim=-1))
    x = (weights @ v).transpose(1, 2).reshape(b, n, width)     # the 8 heads side by side again
    return layer.proj_drop(layer.proj(x))                      # Linear 128 -> 128


def mlp(layer, x):
    """Linear 128 -> 512, GELU, Linear 512 -> 128, with dropout after each."""
    return layer.drop2(layer.fc2(layer.drop1(layer.act(layer.fc1(x)))))


class PrestoYield(nn.Module):
    """The pre-trained Presto encoder and a head (Dropout, Linear 128 -> 1). See the top of the file."""

    def __init__(self, dropout):
        super().__init__()
        whole = presto_code().Presto.construct()                # encoder + decoder
        whole.load_state_dict(presto_weights(), strict=True)
        self.encoder = whole.encoder.to("cpu")                  # the decoder is not used
        self.encoder.pos_embed.requires_grad_(False)            # two fixed tables: they never learn
        self.encoder.month_embed.requires_grad_(False)
        for layer in self.encoder.modules():                    # 4 dropout layers in each block
            if isinstance(layer, nn.Dropout):
                layer.p = float(dropout)
        self.head = nn.Sequential(OrderedDict([("dropout", nn.Dropout(float(dropout))),
                                               ("linear", nn.Linear(128, 1))]))
        nn.init.zeros_(self.head.linear.weight)
        nn.init.zeros_(self.head.linear.bias)
        self.register_buffer("origin", torch.tensor([[1.0, 0.0, 0.0]]), persistent=False)  # latitude 0, longitude 0
        # The head gets (vector - centre). centre = the mean vector of the train fields; it does not learn.
        self.register_buffer("centre", torch.zeros(128))

    def vector(self, x, steps):
        """The vector of each field: 128 numbers. x = (b, c, 17): the c months with a picture;
        steps = (b, c): the month of each (0 = January)."""
        e = self.encoder
        b, c = steps.shape
        month = e.month_embed(steps)                            # (b, c, 32)
        place_in_series = e.pos_embed[0][steps]                 # (b, c, 64)
        tokens = [e.latlon_embed(self.origin).expand(b, 1, -1)]                 # the position token
        for group, channels in GROUPS.items():
            code = e.channel_embed.weight[e.band_group_to_idx[group]].expand(b, c, -1)   # (b, c, 32)
            tokens.append(e.eo_patch_embed[group](x[:, :, channels])
                          + torch.cat((month, code, place_in_series), dim=-1))
        x = torch.cat(tokens, dim=1)                            # (b, 1 + 6c, 128)
        for block in e.blocks:                                  # 2 transformer blocks
            x = x + attention(block.attn, block.norm1(x))
            x = x + mlp(block.mlp, block.norm2(x))
        return e.norm(x.mean(dim=1))

    def forward(self, x, steps):
        """The yield of each field as a z-score."""
        return self.head(self.vector(x, steps) - self.centre).squeeze(-1)

    def set_head(self, weights, bias, centre):
        """Set the head to give weights @ (vector - centre) + bias."""
        with torch.no_grad():
            self.head.linear.weight.copy_(torch.as_tensor(np.asarray(weights, dtype=np.float32)[None, :]))
            self.head.linear.bias.fill_(float(bias))
            self.centre.copy_(torch.as_tensor(np.asarray(centre, dtype=np.float32)))


# ---------------------------------------------------------------- the input

def network_inputs(pictures, ids):
    """The input of the network for the fields `ids` (team pictures, calendar months). Gives
        x      (n, 12, 17) the 10 bands at channels 2 ... 11, NDVI at channel 16, 0 elsewhere
        order  (n, 12)     for each field its months with a picture first, in the order of time
        count  (n,)        how many months have a picture (a month counts when all 10 bands have a value)
    There is no scaling: the bands are reflectance 0 to 1."""
    found = pictures.reindex(list(ids))
    values = np.stack([found[[f"{band}_m{month}" for band in BANDS]].to_numpy(dtype=np.float32)
                       for month in range(1, 13)], axis=1)          # (n, 12, 10)
    present = np.isfinite(values).all(axis=2)                       # (n, 12)
    bands = np.where(present[:, :, None], values, 0.0)
    nir, red = bands[:, :, BANDS.index("b08")], bands[:, :, BANDS.index("b04")]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.where((nir + red) > 0, (nir - red) / (nir + red), 0.0)
    x = np.zeros((len(values), 12, 17), dtype=np.float32)
    x[:, :, 2:12] = bands
    x[:, :, 16] = np.where(present, ndvi, 0.0)
    order = np.argsort(~present, axis=1, kind="stable")
    return {"x": torch.from_numpy(x).to(DEVICE), "order": torch.from_numpy(order.astype(np.int64)).to(DEVICE),
            "count": present.sum(axis=1)}


def data_set(df, y, pictures):
    """One data set for the network, as a dict `ds`: its rows (df), the yields (y), the input of the network
    (x, order, count), the batch size, and the frozen vector of each field."""
    ds = {"df": df, "y": y, "batch_size": batch_size(len(df)), **network_inputs(pictures, df.field_season_id)}
    ds["vectors"] = frozen_vectors(ds)
    return ds


def field_batch(ds, rows):
    """(x, steps) of some fields that all have the same number of months."""
    at = torch.as_tensor(rows, dtype=torch.long, device=DEVICE)
    steps = ds["order"][at, : int(ds["count"][rows[0]])]
    return ds["x"][at.unsqueeze(1), steps], steps


def batches(rows, count, size, rng=None):
    """Cut the rows into batches of at most `size` fields with the same number of months.
    A field with no month is left out. With `rng` the fields and the batches are dealt at random."""
    out = []
    for months in np.unique(count[rows]):
        if months == 0:
            continue
        group = rows[count[rows] == months]
        if rng is not None:
            group = rng.permutation(group)
        out += [group[start:start + size] for start in range(0, len(group), size)]
    if rng is not None:
        out = [out[at] for at in rng.permutation(len(out))]
    return out


def frozen_vectors(ds):
    """The vector of each field from the pre-trained network (no training): (n, 128). NaN for a field
    with no month."""
    model = PrestoYield(0.0).to(DEVICE).eval()
    out = np.full((len(ds["count"]), 128), np.nan)
    with torch.no_grad():
        for block in batches(np.arange(len(ds["count"])), ds["count"], EVAL_BATCH):
            out[block] = model.vector(*field_batch(ds, block)).double().cpu().numpy()
    return out


# ---------------------------------------------------------------- the start of the head: Ridge on the frozen vectors

def scale(X):
    """Columns to mean 0 and SD 1. A column with no spread (SD 1e-12 or less) becomes 0."""
    mean, sd = X.mean(axis=0), X.std(axis=0)
    flat = sd <= 1e-12
    sd = np.where(flat, 1.0, sd)
    scaled = (X - mean) / sd
    scaled[:, flat] = 0.0
    return scaled, mean, sd, flat


def ridge_fit(X, z, alpha):
    """Ridge of z on the columns of X, penalty alpha, a free constant: (weights of the raw columns, constant)."""
    scaled, mean, sd, flat = scale(X)
    U, s, Vt = np.linalg.svd(scaled, full_matrices=False)
    weights = (Vt.T @ (s / (s ** 2 + alpha) * (U.T @ (z - z.mean())))) / sd
    weights[flat] = 0.0
    return weights, float(z.mean() - mean @ weights)


def penalty_by_folds(X, z, folds):
    """The penalty with the lowest error on the inner folds, summed over the folds (each fold scales its
    own columns). A tie goes to the smaller penalty. None when fewer than 2 folds can be used."""
    errors, used = np.zeros(len(ALPHAS)), 0
    for train, val in folds:
        if len(train) < 2 or len(val) == 0:
            continue
        scaled, mean, sd, flat = scale(X[train])
        U, s, Vt = np.linalg.svd(scaled, full_matrices=False)
        projected, level = U.T @ (z[train] - z[train].mean()), z[train].mean()
        held = (X[val] - mean) / sd
        held[:, flat] = 0.0
        held = held @ Vt.T
        for at, alpha in enumerate(ALPHAS):
            errors[at] += float(((z[val] - level - held @ (s / (s ** 2 + alpha) * projected)) ** 2).mean())
        used += 1
    return float(ALPHAS[errors == errors.min()].min()) if used >= 2 else None


def penalty_by_gcv(X, z):
    """The penalty with the lowest generalised cross-validation error n * RSS / (n - df)^2, inside the
    rows (for rows of one fold only). A tie goes to the smaller penalty."""
    n, centred = len(z), z - z.mean()
    U, s, _ = np.linalg.svd(scale(X)[0], full_matrices=False)
    projected = U.T @ centred
    errors = {}
    for alpha in ALPHAS:
        shrink = s ** 2 / (s ** 2 + alpha)
        freedom = float(shrink.sum()) + 1.0
        if n - freedom > 0:
            residual = centred - U @ (shrink * projected)
            errors[float(alpha)] = n * float(residual @ residual) / (n - freedom) ** 2
    return min(errors, key=errors.get) if errors else float(ALPHAS.max())


def head_start(ds, train, usable, mean, sd):
    """The head that a run starts from: the Ridge of z on the frozen vectors of the train fields with a
    month (`usable`). The penalty is chosen on the inner folds of the train rows. Gives (weights, bias,
    centre): the head gives weights @ (vector - centre) + bias."""
    available = np.unique(ds["df"].fold.to_numpy()[train])
    if not np.isin(available, splits.OPEN_FOLDS).all():
        raise ValueError("The Presto head can only fit development folds 1–4")
    X, z = ds["vectors"][usable], (ds["y"][usable] - mean) / sd
    # At the deepest level the rows lie in one fold only; the existing GCV rule uses those rows alone.
    folds = splits.inner_folds(ds["df"], train) if len(available) >= 2 else []
    at = {row: number for number, row in enumerate(usable)}     # row of df -> row of X
    folds = [(np.array([at[row] for row in inner_train if row in at], dtype=int),
              np.array([at[row] for row in inner_val if row in at], dtype=int)) for inner_train, inner_val in folds]
    alpha = penalty_by_folds(X, z, folds)
    if alpha is None:
        alpha = penalty_by_gcv(X, z)
    weights, constant = ridge_fit(X, z, alpha)
    centre = X.mean(axis=0)
    return weights, constant + float(centre @ weights), centre


# ---------------------------------------------------------------- one training run

def predict(model, ds, rows, mean, sd):
    """The yield (t/ha) of the rows. A field with no month gets the train mean."""
    out = np.full(len(rows), mean)
    where = {row: at for at, row in enumerate(rows)}
    model.eval()                                                # dropout off
    with torch.no_grad():
        for block in batches(np.asarray(rows), ds["count"], EVAL_BATCH):
            z = model(*field_batch(ds, block)).double().cpu().numpy()
            out[[where[row] for row in block]] = mean + sd * z
    return out


def train_network(ds, train, setting, seed, epochs, val=None):
    """Train `epochs` epochs on the train rows, from P0. Gives (model, mean, sd, curve). With `val` rows the
    curve has one line per epoch: the validation error after it (epoch 0 = before any step)."""
    y = ds["y"]
    mean, sd = float(y[train].mean()), float(y[train].std())
    sd = sd if sd > 0 else 1.0
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = PrestoYield(setting["dropout"]).to(DEVICE)
    optimizer = (torch.optim.AdamW if setting["optimizer"] == "adamw" else torch.optim.Adam)(
        [{"params": list(model.head.parameters()), "lr": setting["lr"] * HEAD_LR_FACTOR},
         {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": setting["lr"]}],
        weight_decay=setting["weight_decay"], fused=DEVICE.type == "cuda")
    target = np.zeros(len(y), dtype=np.float32)
    target[train] = (y[train] - mean) / sd                      # only the train rows get a target
    target = torch.as_tensor(target, device=DEVICE)
    rng = np.random.default_rng(seed)
    usable = train[ds["count"][train] > 0]                      # a field with no month is never shown
    if len(usable) >= 2:
        starts = ds.get("head_cache")
        if starts is None:
            start = head_start(ds, train, usable, mean, sd)
        else:
            key = train.tobytes()
            if key not in starts:
                starts[key] = head_start(ds, train, usable, mean, sd)
            start = starts[key]
        model.set_head(*start)
    curve = [validation(model, ds, val, mean, sd, 0, np.nan)] if val is not None else []
    for epoch in range(1, epochs + 1):
        model.train()                                           # dropout on
        total, seen = 0.0, 0
        for block in batches(usable, ds["count"], ds["batch_size"], rng):
            at = torch.as_tensor(block, dtype=torch.long, device=DEVICE)
            loss = nn.functional.mse_loss(model(*field_batch(ds, block)), target[at])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], GRAD_CLIP)
            optimizer.step()
            total += float(loss.detach()) * len(block)
            seen += len(block)
        if val is not None:
            curve.append(validation(model, ds, val, mean, sd, epoch, total / seen if seen else np.nan))
    return model, mean, sd, curve


def validation(model, ds, val, mean, sd, epoch, train_loss):
    """One line of a curve: the train loss of the epoch, and the error on the validation rows."""
    truth = ds["y"][val]
    error = (truth - predict(model, ds, val, mean, sd)) ** 2
    spread = float(((truth - truth.mean()) ** 2).sum())
    return {"epoch": epoch, "train_loss": train_loss, "val_mse": float(error.mean()),
            "val_r2": 1.0 - float(error.sum()) / spread if spread > 0 else np.nan}


def train_and_predict(ds, train, test, setting, epochs, seed):
    """Train on the train rows, predict the test rows (t/ha). With epochs = 0 this is P0."""
    model, mean, sd, _ = train_network(ds, train, setting, seed, epochs)
    return predict(model, ds, test, mean, sd)


def checkpoint_directory(root, df, pictures, fold_sha):
    """Bind reusable fits to this survey's ordered rows, labels, pictures, spatial folds and training code."""
    digest = hashlib.sha256(fold_sha.encode())
    columns = ["field_season_id", "fold", "yield_t_ha", *[c for c in df if c.startswith("gap_")]]
    for frame in [df[columns], pictures.reindex(df.field_season_id)]:
        digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype="<u8").tobytes())
    for path in [__file__, PRESTO_CODE, PRESTO_WEIGHTS, splits.__file__]:
        with open(path, "rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    digest.update(json.dumps([BANDS, GRID, SEEDS, EPOCHS, ALPHAS.tolist(), torch.__version__, np.__version__,
                              torch.version.cuda, str(DEVICE)], sort_keys=True).encode())
    directory = Path(root) / str(df.data_set.iloc[0]) / digest.hexdigest()
    if os.name == "nt":
        location = str(directory.resolve())
        if not location.startswith("\\\\?\\"):
            location = "UNC" + location[1:] if location.startswith("\\\\") else location
            directory = Path("\\\\?\\" + location)
    return directory


def saved_fit(ds, memo, name, seed, epochs, train, evaluated, kind, compute):
    """Reuse one complete numerical fit, optionally checkpointing each curve or prediction across restarts."""
    rows = hashlib.sha256(len(train).to_bytes(8, "little"))
    rows.update(np.asarray(train, dtype="<i8").tobytes())
    rows.update(np.asarray(evaluated, dtype="<i8").tobytes())
    key = f"{kind}_{name}_{seed}_{epochs}_{rows.hexdigest()}"
    if key in memo:
        return memo[key]
    directory = ds.get("checkpoint_dir")
    path = directory / f"{key}.jsonl" if directory is not None else None
    if path is not None and path.is_file():
        value = json.loads(path.read_text(encoding="utf-8"))
        if kind == "predict":
            value = np.asarray(value, dtype=float)
    else:
        value = compute()
        if path is not None:
            directory.mkdir(parents=True, exist_ok=True)
            # A partial write can never look like a completed fit after a restart.
            temporary = path.with_suffix(f".{os.getpid()}.tmp.jsonl")
            temporary.write_text(json.dumps(value.tolist() if kind == "predict" else value), encoding="utf-8")
            temporary.replace(path)
            if len(memo) % 12 == 0:
                print(f"    {ds['df'].data_set.iloc[0]} {directory.name}: {len(memo) + 1} fits available", flush=True)
    memo[key] = value
    return value


# ---------------------------------------------------------------- choose the setting and the epochs

def curve(ds, train, val, name, seed, memo):
    """The 41 lines of the curve of one setting (epochs 0 ... 40). The same run is made only once."""
    return saved_fit(ds, memo, name, seed, EPOCHS, train, val, "curve",
                     lambda: train_network(ds, train, GRID[name], seed, EPOCHS, val)[3])


def choose(curves):
    """The setting and the number of epochs with the lowest validation error, as the mean over the inner
    folds. A tie goes to the earlier setting and to fewer epochs. curves[name] = one curve per inner fold.
    Gives (setting, epochs, error, {setting: [its best epochs, its error]})."""
    best, table = None, {}
    for name, folds in curves.items():
        mean = np.mean(np.asarray(folds, dtype=float), axis=0)
        mean = np.where(np.isfinite(mean), mean, np.inf)
        epochs = int(np.argmin(mean))                           # the first minimum: fewer epochs
        table[name] = (epochs, float(mean[epochs]))
        if best is None or mean[epochs] < best[2]:              # strictly lower: the earlier setting keeps a tie
            best = (name, epochs, float(mean[epochs]))
    return (*best, table)


def fit(ds, train, test, names, seeds, memo):
    """FIT(train, test): for each inner fold of the train rows and each setting, a curve run (seed 1).
    Choose the setting and the epochs on the mean curve. Then train on all train rows with that choice,
    once per seed, and predict the test rows. Gives (mean of the seeds, {seed: prediction}, choice, curve lines)."""
    curves, lines = {name: [] for name in names}, []
    for number, (inner_train, inner_val) in enumerate(splits.inner_folds(ds["df"], train)):
        for name in names:
            found = curve(ds, inner_train, inner_val, name, seeds[0], memo)
            curves[name].append([line["val_mse"] for line in found])
            lines += [{"inner_fold": number, "config": name, "seed": seeds[0], "n_train": len(inner_train),
                       "n_val": len(inner_val), **line} for line in found]
    name, epochs, error, table = choose(curves)
    each = {seed: saved_fit(ds, memo, name, seed, epochs, train, test, "predict",
                            lambda: train_and_predict(ds, train, test, GRID[name], epochs, seed)) for seed in seeds}
    choice = {"config": name, "epochs": epochs, "val_mse": error, "n_fit": len(train), "n_predicted": len(test),
              "best_per_config": table}
    return np.mean(list(each.values()), axis=0), each, choice, lines
