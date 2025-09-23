import logging
import sys
from omegaconf import OmegaConf

from utils.dist import is_main_process

class LoggerWriter:
    def __init__(self, log_filename):
        self.log_filename = log_filename

    def write(self, message):
        if message != "\n":  
            with open(self.log_filename, "a") as log_file:
                log_file.write(message + "\n")

    def flush(self):
        pass


def log_separator(message=""):
    if is_main_process():
        logging.info("-" * 30 + f" {message} " + "-" * 30 + "\n")


def metric_logger(message=""):
    if is_main_process():
        logging.info(f"{message} ")


def setup_logging(log_filename, 
                  use_loggerwriter = False,
                  config: OmegaConf = None,
                  use_checkpoint: bool = False,
                  **args):
    logging.basicConfig(
        filename=log_filename,
        filemode='a',  # 'a' for adding, 'w' for overwriting
        level=logging.INFO,
        format='%(message)s'  
    )

    if not use_checkpoint:
        log_separator("Logging Setup Complete")
        
        log_separator("Loaded Configuration")
        # for param, value in args.items():
        #     logging.info(f'"{param}": {value}')
        if is_main_process():
            logging.info(OmegaConf.to_yaml(config))
    else:
        log_separator("Continue Training")

    # overwrite print
    if use_loggerwriter:
        sys.stdout = LoggerWriter(log_filename)  
        sys.stderr = LoggerWriter(log_filename) 


def remove_logger():
    logger = logging.getLogger()
    
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)