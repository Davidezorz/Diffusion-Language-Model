import torch
import torch.nn.functional as F

import lightning as L
import transformers



class  GPT(L.LightningModule):

    def __init__(self, backbone, tokenizer, learning_rate=5e-5,
                warmup_steps=1000,):
        
        super().__init__()
        self.weights_folder = '.weights/'

        self.tokenizer = tokenizer
        if self.tokenizer.bos_token_id is None:
            self.tokenizer.bos_token_id = self.tokenizer.eos_token_id

        self.vocab_size = self.tokenizer.vocab_size

        self.backbone = backbone
        self.learning_rate = learning_rate
        self.warmup_steps=warmup_steps


    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.backbone.parameters(),
            lr    = self.learning_rate,
            betas =(0.9, 0.999),
            eps   = 1e-8,
            weight_decay = 0)

        scheduler = transformers.get_constant_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=self.warmup_steps
        )
        """
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer=optimizer,
            start_factor=1.0, 
            end_factor=0.1,
            total_iters=2500
        )
        """
        scheduler_dict = {
            'scheduler': scheduler,
            'interval': 'step',
            'monitor': 'val/loss',
            'name': 'trainer/lr',
        }

        print(
            f"[OPTIMIZER] lr={self.learning_rate}, "
            f"warmup_steps={self.warmup_steps}"
        )
        return [optimizer], [scheduler_dict]


    def on_save_checkpoint(self, checkpoint):
        if hasattr(self.trainer.train_dataloader.sampler, 'state_dict'):
            checkpoint['sampler_state'] = self.trainer.train_dataloader.sampler.state_dict()


    def on_load_checkpoint(self, checkpoint):
        if 'sampler_state' in checkpoint:
            self.saved_sampler_state = checkpoint['sampler_state']


    def on_train_start(self):
        if hasattr(self, 'saved_sampler_state'):
            self.trainer.train_dataloader.sampler.load_state_dict(self.saved_sampler_state)
            del self.saved_sampler_state


    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)


