// Keep the companion cartridge implementation together for upstream updates.
#[allow(dead_code)]
mod ikv;
mod pi_cache;
mod pi_output;
mod pi_protocol;
mod pi_server;

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("serve-pi") => {
            if let Err(error) = pi_server::main() {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
        Some("--help" | "-h") | None => println!("{}", pi_server::USAGE),
        Some(command) => {
            eprintln!("unknown command {command}\n{}", pi_server::USAGE);
            std::process::exit(2);
        }
    }
}
