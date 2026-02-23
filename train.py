import os
import copy
from models.interpretable_diffusion.gaussian_diffusion import Diffusion_TS
from torch.utils.data import TensorDataset
import torch
from tqdm import tqdm
import argparse


# =========================================================
# EMA 更新函数
# =========================================================
@torch.no_grad()
def update_ema(ema_model, model, decay):
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(decay).add_(param.data, alpha=1 - decay)


# =========================================================
# Args
# =========================================================
def get_args():
    parser = argparse.ArgumentParser(description="Train FM-TS on Synthetic Time Series")

    parser.add_argument("--seq_len", type=int, default=3072)
    parser.add_argument("--feature_size", type=int, default=1)

    parser.add_argument("--n_layer_enc", type=int, default=4)
    parser.add_argument("--n_layer_dec", type=int, default=4)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)

    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)

    parser.add_argument("--ema_decay", type=float, default=0.999)

    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints")

    return parser.parse_args()


# =========================================================
# Training
# =========================================================
def train(args):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.ckpt_dir, exist_ok=True)

    # -------------------------
    # Main model
    # -------------------------
    model = Diffusion_TS(
        seq_length=args.seq_len,
        feature_size=args.feature_size,
        n_layer_enc=args.n_layer_enc,
        n_layer_dec=args.n_layer_dec,
        d_model=args.d_model,
        n_heads=args.n_heads,
        mlp_hidden_times=4,
        attn_pd=0.0,
        resid_pd=0.0,
        kernel_size=1,
        padding_size=0,
    ).to(device)

    # -------------------------
    # EMA model
    # -------------------------
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)

    # -------------------------
    # Dataset
    # -------------------------
    full_data = torch.load("./datasets/synthetic_u_3072.pt", map_location="cpu").float()
    train_set = TensorDataset(full_data)

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=True
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    model.train()

    # =========================================================
    # Loss logging setup
    # =========================================================
    loss_txt_path = os.path.join(args.ckpt_dir, "loss_log.txt")
    loss_pt_path = os.path.join(args.ckpt_dir, "loss_curve.pt")

    epoch_losses = []

    with open(loss_txt_path, "w") as f:
        f.write("epoch,avg_loss\n")

    # =========================================================
    # Training Loop
    # =========================================================
    for epoch in range(args.epochs):

        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")

        for batch in pbar:

            x = batch[0].to(device)
            x = x.permute(0, 2, 1)

            optimizer.zero_grad()
            loss = model(x)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            update_ema(ema_model, model, args.ema_decay)

            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)
        epoch_losses.append(avg_loss)

        print(f"Epoch {epoch} | Avg Loss: {avg_loss:.6f}")

        # -------------------------
        # 写入 txt
        # -------------------------
        with open(loss_txt_path, "a") as f:
            f.write(f"{epoch},{avg_loss:.8f}\n")
            f.flush()

        # -------------------------
        # 保存 pt
        # -------------------------
        torch.save(epoch_losses, loss_pt_path)

    # =========================================================
    # 保存模型
    # =========================================================
    torch.save(
        {
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": vars(args),
        },
        os.path.join(args.ckpt_dir, "ckpt_last.pt")
    )

    print("Training finished. Model + EMA saved.")
    print(f"Loss curve saved to {loss_txt_path}")


# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    args = get_args()
    train(args)